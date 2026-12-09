//! Dequantization, one function per GGML type, behind the single generic
//! entry point [`dequantize`].
//!
//! Every block layout here is ported field-for-field from llama.cpp/GGML's
//! `ggml-quants.c` and `ggml-common.h`; none of it is derivable from the
//! GGUF specification alone. Adding a format means adding one function and
//! one match arm.

use crate::error::GgufError;
use crate::fp16::f16_to_f32;
use crate::ggml_type::GgmlType;

/// Dequantizes `raw` (exactly `element_count` elements, packed per
/// `ggml_type`'s layout) into a flat `f32` vector.
///
/// # Errors
///
/// Returns `GgufError::UnsupportedDequant` for a type with no dequant
/// function yet, or `GgufError::TruncatedTensorData` if `raw` is shorter
/// than the type's layout requires for `element_count` elements.
pub fn dequantize(
    ggml_type: GgmlType,
    raw: &[u8],
    element_count: u64,
) -> Result<Vec<f32>, GgufError> {
    match ggml_type {
        GgmlType::F32 => dequantize_f32(raw, element_count),
        GgmlType::F16 => dequantize_f16(raw, element_count),
        GgmlType::Q8_0 => dequantize_q8_0(raw, element_count),
        GgmlType::Q2K => dequantize_q2_k(raw, element_count),
        GgmlType::Q3K => dequantize_q3_k(raw, element_count),
        GgmlType::Q4K => dequantize_q4_k(raw, element_count),
        GgmlType::Q5K => dequantize_q5_k(raw, element_count),
        GgmlType::Q6K => dequantize_q6_k(raw, element_count),
        GgmlType::Iq2Xxs => dequantize_iq2_xxs(raw, element_count),
        GgmlType::Iq2S => dequantize_iq2_s(raw, element_count),
        GgmlType::Iq3Xxs => dequantize_iq3_xxs(raw, element_count),
        GgmlType::Iq4Xs => dequantize_iq4_xs(raw, element_count),
        GgmlType::Iq1S => dequantize_iq1_s(raw, element_count),
        other => Err(GgufError::UnsupportedDequant(other)),
    }
}

/// Exact on-disk byte length of `element_count` elements packed in
/// `ggml_type`'s layout — the same arithmetic [`dequantize`] uses to walk
/// blocks, exposed so a caller can size a buffer without dequantizing.
///
/// This is what separates a tensor's *data* from the alignment padding
/// [`crate::tensor_byte_span`] includes: a GPU kernel that derives its row
/// count from `buffer_len / row_bytes` gets the wrong answer if the padding
/// is left on. Returns `None` for a type with no dequant function (so no
/// known layout), or if `element_count` is not a whole number of blocks.
#[must_use]
pub fn quantized_byte_len(ggml_type: GgmlType, element_count: u64) -> Option<u64> {
    let (block_elements, block_bytes): (usize, usize) = match ggml_type {
        GgmlType::F32 => (1, 4),
        GgmlType::F16 => (1, 2),
        GgmlType::Q8_0 => (QK8_0, BLOCK_Q8_0_SIZE),
        GgmlType::Q2K => (QK_K, BLOCK_Q2_K_SIZE),
        GgmlType::Q3K => (QK_K, BLOCK_Q3_K_SIZE),
        GgmlType::Q4K => (QK_K, BLOCK_Q4_K_SIZE),
        GgmlType::Q5K => (QK_K, BLOCK_Q5_K_SIZE),
        GgmlType::Q6K => (QK_K, BLOCK_Q6_K_SIZE),
        GgmlType::Iq2Xxs => (QK_K, BLOCK_IQ2_XXS_SIZE),
        GgmlType::Iq2S => (QK_K, BLOCK_IQ2_S_SIZE),
        GgmlType::Iq3Xxs => (QK_K, BLOCK_IQ3_XXS_SIZE),
        GgmlType::Iq4Xs => (QK_K, BLOCK_IQ4_XS_SIZE),
        GgmlType::Iq1S => (QK_K, BLOCK_IQ1_S_SIZE),
        _ => return None,
    };
    let block_elements = u64::try_from(block_elements).ok()?;
    if element_count % block_elements != 0 {
        return None;
    }
    (element_count / block_elements).checked_mul(u64::try_from(block_bytes).ok()?)
}

fn dequantize_f32(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let n = usize::try_from(element_count).unwrap_or(0);
    require_len(raw, n * 4)?;
    Ok(raw[..n * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn dequantize_f16(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let n = usize::try_from(element_count).unwrap_or(0);
    require_len(raw, n * 2)?;
    Ok(raw[..n * 2]
        .chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// `QK8_0`: elements per `Q8_0` block.
const QK8_0: usize = 32;
/// `block_q8_0` on-disk size: 2 bytes `d` (fp16) + 32 signed 8-bit quants.
const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;

/// `Q8_0`: one fp16 scale per 32-element block, each element a signed 8-bit
/// quant. The simplest layout in the format — no sub-block scales, no
/// packed nibbles — `y[j] = d * qs[j]`.
///
/// Ported field-for-field from `dequantize_row_q8_0` in llama.cpp/GGML
/// (`ggml-quants.c`); block layout from `ggml-common.h`'s `block_q8_0`.
fn dequantize_q8_0(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK8_0 != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q8_0));
    }
    let nb = element_count / QK8_0;
    require_len(raw, nb * BLOCK_Q8_0_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_Q8_0_SIZE].chunks_exact(BLOCK_Q8_0_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &byte in &block[2..2 + QK8_0] {
            // GGML's `qs` field is `int8_t`: reinterpret the raw byte as
            // signed before scaling.
            #[allow(clippy::cast_possible_wrap)] // exact reinterpretation, not a real cast
            let q = byte as i8;
            y.push(d * f32::from(q));
        }
    }
    Ok(y)
}

/// `QK_K`: elements per K-quant super-block. Fixed across all K-quant
/// formats (`Q2_K`..`Q6_K`), only the per-block byte layout differs.
const QK_K: usize = 256;
/// `block_q2_K` on-disk size: 16 bytes packed 4-bit (scale, min) pairs +
/// 64 bytes of 2-bit quants + 2 bytes `d` (fp16) + 2 bytes `dmin` (fp16).
const BLOCK_Q2_K_SIZE: usize = 16 + 64 + 2 + 2;

/// `Q2_K`: 2 bits per weight plus a 4-bit (scale, min) pair per 16-element
/// sub-block, scaled by two per-super-block fp16 factors (`d`, `dmin`).
///
/// Ported field-for-field from `dequantize_row_q2_K` in llama.cpp/GGML.
fn dequantize_q2_k(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q2K));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_Q2_K_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_Q2_K_SIZE].chunks_exact(BLOCK_Q2_K_SIZE) {
        let scales = &block[0..16];
        let qs = &block[16..80];
        let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));

        let mut is = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..half * 32 + 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0xF);
                let ml = dmin * f32::from(sc >> 4);
                for &byte in &q[0..16] {
                    let v = (byte >> shift) & 3;
                    y.push(dl * f32::from(v) - ml);
                }

                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0xF);
                let ml = dmin * f32::from(sc >> 4);
                for &byte in &q[16..32] {
                    let v = (byte >> shift) & 3;
                    y.push(dl * f32::from(v) - ml);
                }

                shift += 2;
            }
        }
    }
    Ok(y)
}

/// `block_q3_K` on-disk size: 32 bytes high-bit mask + 64 bytes low 2-bit
/// quants + 12 bytes packed 6-bit scales + 2 bytes `d` (fp16).
const BLOCK_Q3_K_SIZE: usize = 32 + 64 + 12 + 2;

/// `Q3_K`: 3 bits per weight (2 low bits in `qs`, 1 high bit in `hmask`)
/// plus a 6-bit scale per 16-element sub-block, scaled by one
/// per-super-block fp16 factor (`d`). No separate `dmin` as in `Q2_K`;
/// values are signed, `low_bits - 4` when the high-bit mask is clear and
/// `low_bits` when set, giving the range -4..3.
///
/// Ported field-for-field from `dequantize_row_q3_K` in llama.cpp/GGML,
/// including its `kmask1`/`kmask2` scale unpacking.
#[allow(clippy::cast_precision_loss)] // scales-32 and low-bias are single-digit/small ints, exact in f32
fn dequantize_q3_k(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q3K));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_Q3_K_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_Q3_K_SIZE].chunks_exact(BLOCK_Q3_K_SIZE) {
        let hmask = &block[0..32];
        let qs = &block[32..96];
        let scales_raw = &block[96..108];
        let d_all = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

        // The 12 raw scale bytes hold sixteen 6-bit signed values, biased by
        // +32, packed low-4-bits/high-2-bits across three-then-one u32
        // words. Same shuffle as llama.cpp's `aux[]`, written with explicit
        // little-endian byte operations rather than the C version's pointer
        // reinterpretation.
        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes(scales_raw[0..4].try_into().unwrap());
        aux[1] = u32::from_le_bytes(scales_raw[4..8].try_into().unwrap());
        aux[2] = u32::from_le_bytes(scales_raw[8..12].try_into().unwrap());
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

        let mut scale_bytes = [0u8; 16];
        scale_bytes[0..4].copy_from_slice(&aux[0].to_le_bytes());
        scale_bytes[4..8].copy_from_slice(&aux[1].to_le_bytes());
        scale_bytes[8..12].copy_from_slice(&aux[2].to_le_bytes());
        scale_bytes[12..16].copy_from_slice(&aux[3].to_le_bytes());
        #[allow(clippy::cast_possible_wrap)] // reinterpreting cast, matches C's (int8_t*) cast
        let scales = scale_bytes.map(|b| i32::from(b as i8));

        let mut is = 0usize;
        let mut m: u8 = 1;
        for half in 0..2 {
            let q = &qs[half * 32..half * 32 + 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let dl = d_all * (scales[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let low = i32::from((q[l] >> shift) & 3);
                    let bias = if hmask[l] & m == 0 { 4 } else { 0 };
                    y.push(dl * (low - bias) as f32);
                }

                let dl = d_all * (scales[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let low = i32::from((q[l + 16] >> shift) & 3);
                    let bias = if hmask[l + 16] & m == 0 { 4 } else { 0 };
                    y.push(dl * (low - bias) as f32);
                }

                shift += 2;
                m <<= 1;
            }
        }
    }
    Ok(y)
}

/// 12 packed bytes holding sixteen 6-bit (scale, min) pairs. Shared by
/// `Q4_K` and `Q5_K`, which differ only in quant bit-width and `qh`.
const K_SCALE_SIZE: usize = 12;

/// Unpacks sub-block `j`'s 6-bit (scale, min) pair from `Q4_K`/`Q5_K`'s
/// 12-byte `scales` array.
///
/// Not a fixed-stride unpack: the first 4 sub-blocks store their 6-bit
/// values directly in the low 6 bits of `scales[j]`/`scales[j + 4]`, while
/// the last 4 borrow their high 2 bits from the first 4's high nibbles.
/// Ported from `get_scale_min_k4` in llama.cpp/GGML.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// `block_q4_K` on-disk size: 2 bytes `d` (fp16) + 2 bytes `dmin` (fp16) +
/// 12 bytes packed 6-bit (scale, min) pairs + 128 bytes 4-bit quants.
const BLOCK_Q4_K_SIZE: usize = 2 + 2 + K_SCALE_SIZE + 128;

/// `Q4_K`: 4 bits per weight, two 32-element nibble-packed halves per
/// 64-element iteration, times a 6-bit (scale, min) pair per 32-element
/// sub-block, scaled by two per-super-block fp16 factors (`d`, `dmin`).
///
/// Ported field-for-field from `dequantize_row_q4_K` in llama.cpp/GGML.
fn dequantize_q4_k(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q4K));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_Q4_K_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_Q4_K_SIZE].chunks_exact(BLOCK_Q4_K_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qs = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + 128];

        let mut is = 0usize;
        for j in (0..QK_K).step_by(64) {
            let q = &qs[j / 2..j / 2 + 32];
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = dmin * f32::from(m);
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = dmin * f32::from(m);
            for &byte in q {
                y.push(d1 * f32::from(byte & 0xF) - m1);
            }
            for &byte in q {
                y.push(d2 * f32::from(byte >> 4) - m2);
            }
            is += 2;
        }
    }
    Ok(y)
}

/// `block_q5_K` on-disk size: 2 bytes `d` (fp16) + 2 bytes `dmin` (fp16) +
/// 12 bytes packed 6-bit (scale, min) pairs + 32 bytes high-bit quants +
/// 128 bytes low 4-bit quants.
const BLOCK_Q5_K_SIZE: usize = 2 + 2 + K_SCALE_SIZE + 32 + 128;

/// `Q5_K`: `Q4_K` plus one extra high bit per weight, held in `qh` (one bit
/// per weight, selected by a rotating `u1`/`u2` mask that advances 2 bits
/// per 64-element iteration) and added as `+16` before scaling. Otherwise
/// structurally identical to `Q4_K`.
///
/// Ported field-for-field from `dequantize_row_q5_K` in llama.cpp/GGML,
/// including the `u1`/`u2` mask rotation.
fn dequantize_q5_k(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q5K));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_Q5_K_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_Q5_K_SIZE].chunks_exact(BLOCK_Q5_K_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qh = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + 32];
        let qs = &block[4 + K_SCALE_SIZE + 32..4 + K_SCALE_SIZE + 32 + 128];

        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in (0..QK_K).step_by(64) {
            let ql = &qs[j / 2..j / 2 + 32];
            // `qh` is deliberately NOT windowed by `j`: it is the same 32
            // bytes every iteration, and only the `u1`/`u2` mask selects
            // which of its 4 high-bit planes this iteration reads. In the C
            // reference only `ql` and the masks advance.
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = dmin * f32::from(m);
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = dmin * f32::from(m);
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                y.push(d1 * f32::from((ql[l] & 0xF) + hi) - m1);
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                y.push(d2 * f32::from((ql[l] >> 4) + hi) - m2);
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(y)
}

/// `block_q6_K` on-disk size: 128 bytes low 4-bit quants + 64 bytes high
/// 2-bit quants + 16 bytes signed 8-bit sub-block scales + 2 bytes `d` (fp16).
const BLOCK_Q6_K_SIZE: usize = 128 + 64 + 16 + 2;

/// `Q6_K`: 6 bits per weight (4 low bits in `ql`, 2 high bits in `qh`,
/// unsigned 0..63 biased by -32 to signed -32..31) times a per-16-element
/// signed 8-bit scale, times one per-super-block fp16 factor (`d`). The only
/// K-quant with neither a separate min nor a high-bit mask; its high bits
/// are packed two per byte across four quads instead.
///
/// Ported field-for-field from `dequantize_row_q6_K` in llama.cpp/GGML,
/// including its two-pass-of-128 inner loop, where each half reuses the same
/// `ql`/`qh`/`scales` sub-windows.
#[allow(clippy::similar_names)] // ql/qh are GGML's own field names (low/high quant bits)
fn dequantize_q6_k(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Q6K));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_Q6_K_SIZE)?;

    let mut y = vec![0.0f32; element_count];
    for (block_idx, block) in raw[..nb * BLOCK_Q6_K_SIZE]
        .chunks_exact(BLOCK_Q6_K_SIZE)
        .enumerate()
    {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let base = block_idx * QK_K;

        for outer in 0..2 {
            let ql_w = &ql[outer * 64..outer * 64 + 64];
            let qh_w = &qh[outer * 32..outer * 32 + 32];
            let sc_w = &sc[outer * 8..outer * 8 + 8];
            let y_base = base + outer * 128;

            #[allow(clippy::cast_possible_wrap)] // matches C's (int8_t) cast on a signed-scale byte
            let scale_at = |i: usize| f32::from(sc_w[i] as i8);

            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql_w[l] & 0xF) | ((qh_w[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql_w[l + 32] & 0xF) | (((qh_w[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql_w[l] >> 4) | (((qh_w[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql_w[l + 32] >> 4) | (((qh_w[l] >> 6) & 3) << 4)) - 32;

                #[allow(clippy::cast_precision_loss)] // q1..q4 are in -32..31, exact in f32
                {
                    y[y_base + l] = d * scale_at(is) * q1 as f32;
                    y[y_base + l + 32] = d * scale_at(is + 2) * q2 as f32;
                    y[y_base + l + 64] = d * scale_at(is + 4) * q3 as f32;
                    y[y_base + l + 96] = d * scale_at(is + 6) * q4 as f32;
                }
            }
        }
    }
    Ok(y)
}

/// `block_iq2_xxs` on-disk size: 2 bytes `d` (fp16) + 32 packed `u16` `qs`
/// (64 bytes) — 66 bytes for 256 elements, ~2.0625 bits/weight.
const BLOCK_IQ2_XXS_SIZE: usize = 2 + 64;

/// `IQ2_XXS`: each group of 8 weights is one entry from a fixed 256-point
/// codebook (`IQ2XXS_GRID`), scaled by a per-32-element block factor times
/// the per-super-block `d`. Per-weight signs come from a second fixed table
/// rather than a stored bit per weight.
///
/// Ported field-for-field, including both lookup tables, from
/// `dequantize_row_iq2_xxs`, `iq2xxs_grid` and `ksigns_iq2xs` in
/// llama.cpp/GGML.
fn dequantize_iq2_xxs(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Iq2Xxs));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_IQ2_XXS_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_IQ2_XXS_SIZE].chunks_exact(BLOCK_IQ2_XXS_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..66];

        for ib32 in 0..QK_K / 32 {
            let chunk = &qs[ib32 * 8..ib32 * 8 + 8];
            let aux1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            #[allow(clippy::cast_precision_loss)] // aux1>>28 is 0..15, exact in f32
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4u32 {
                let grid = IQ2XXS_GRID[chunk[l as usize] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let sign = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y.push(db * f32::from(grid[j]) * sign);
                }
            }
        }
    }
    Ok(y)
}

/// `block_iq3_xxs` on-disk size: 2 bytes `d` (fp16) + 96 bytes `qs`. The
/// latter is 64 bytes of grid-index pairs followed by 32 bytes of packed
/// scale/sign `u32`s in the same array, not a separate field:
/// `scales_and_signs` is `qs + QK_K/4`.
const BLOCK_IQ3_XXS_SIZE: usize = 2 + 96;

/// `IQ3_XXS`: the same shape as `IQ2_XXS` (fixed codebook, shared sign
/// tables, per-32-element scale in the top 4 bits of a packed `u32`) at 3
/// bits per weight. Each 4-weight half-group, rather than each 8-weight
/// group, is one entry from a different 256-point codebook (`IQ3XXS_GRID`,
/// `u32` rather than `u64`), so an 8-weight group draws from two entries.
///
/// Ported field-for-field, including the codebook, from
/// `dequantize_row_iq3_xxs` and `iq3xxs_grid` in llama.cpp/GGML.
fn dequantize_iq3_xxs(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Iq3Xxs));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_IQ3_XXS_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_IQ3_XXS_SIZE].chunks_exact(BLOCK_IQ3_XXS_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..66];
        let scales_and_signs = &block[66..98];

        for ib32 in 0..QK_K / 32 {
            let aux32 =
                u32::from_le_bytes(scales_and_signs[ib32 * 4..ib32 * 4 + 4].try_into().unwrap());
            #[allow(clippy::cast_precision_loss)] // aux32>>28 is 0..15, exact in f32
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4usize {
                let idx1 = qs[ib32 * 8 + 2 * l] as usize;
                let idx2 = qs[ib32 * 8 + 2 * l + 1] as usize;
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[idx1].to_le_bytes();
                let grid2 = IQ3XXS_GRID[idx2].to_le_bytes();
                for j in 0..4 {
                    let sign = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y.push(db * f32::from(grid1[j]) * sign);
                }
                for j in 0..4 {
                    let sign = if signs & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y.push(db * f32::from(grid2[j]) * sign);
                }
            }
        }
    }
    Ok(y)
}

/// `block_iq4_xs` on-disk size: 2 bytes `d` (fp16) + 2 bytes `scales_h`
/// (`u16`) + 4 bytes `scales_l` + 128 bytes `qs`.
const BLOCK_IQ4_XS_SIZE: usize = 2 + 2 + 4 + 128;

/// 16-entry non-uniform codebook shared by `IQ4_NL` and `IQ4_XS`. Not a
/// linear level set like the `Q*_K` formats: the values are asymmetric
/// around zero. Verbatim from `kvalues_iq4nl` in llama.cpp/GGML.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// `IQ4_XS`: 4 bits per weight, non-uniform through `KVALUES_IQ4NL` rather
/// than a linear `0..15` range. One 6-bit signed scale (`ls - 32`, with `ls`
/// assembled from a 4-bit `scales_l` nibble and a 2-bit `scales_h` pair) per
/// 32-element sub-block, and one per-super-block fp16 factor `d`. There is
/// no separate `dmin`: the codebook's asymmetry serves that role.
///
/// Ported field-for-field from `dequantize_row_iq4_xs` in llama.cpp/GGML.
#[allow(clippy::cast_precision_loss)] // ls-32 is in -32..31, exact in f32
fn dequantize_iq4_xs(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Iq4Xs));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_IQ4_XS_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_IQ4_XS_SIZE].chunks_exact(BLOCK_IQ4_XS_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..QK_K / 32 {
            let ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
            let ls_high = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = i32::from(ls_low | (ls_high << 4));
            let dl = d * (ls - 32) as f32;

            let q = &qs[ib * 16..ib * 16 + 16];
            for &byte in q {
                y.push(dl * f32::from(KVALUES_IQ4NL[usize::from(byte & 0xF)]));
            }
            for &byte in q {
                y.push(dl * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]));
            }
        }
    }
    Ok(y)
}

const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)] // verbatim byte values from ggml-common.h, not meant to be grouped
const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

/// `block_iq2_s` on-disk size: 2 bytes `d` (fp16) + 64 bytes `qs` + 8 bytes
/// `qh` + 8 bytes `scales`. The 64 `qs` bytes split in half at runtime: the
/// first 32 are grid indices, the second 32 are per-weight sign bytes,
/// aliased as `signs` in llama.cpp rather than stored as a separate field.
const BLOCK_IQ2_S_SIZE: usize = 2 + 64 + 8 + 8;

/// `IQ2_S`: 2.5 bits per weight, over a 1024-point codebook (`IQ2S_GRID`)
/// indexed by a 10-bit index combining an 8-bit `qs` byte with 2 high bits
/// from `qh`. Reuses `IQ2_XXS`'s sign tables and a `Q4_K`-style
/// per-32-element two-nibble scale byte.
///
/// Ported field-for-field, including the codebook, from
/// `dequantize_row_iq2_s` and `iq2s_grid` in llama.cpp/GGML.
#[allow(clippy::similar_names)] // qs_byte/qh_byte are GGML's own field names
fn dequantize_iq2_s(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Iq2S));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_IQ2_S_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_IQ2_S_SIZE].chunks_exact(BLOCK_IQ2_S_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..66];
        let qh = &block[66..74];
        let scales = &block[74..82];
        // `qs`'s second half is aliased as per-weight sign bytes:
        // `signs = qs + QK_K/8` in the C reference, not a separate field.
        let signs = &qs[32..64];

        for ib32 in 0..QK_K / 32 {
            let scale_byte = scales[ib32];
            let db = [
                d * (0.5 + f32::from(scale_byte & 0xF)) * 0.25,
                d * (0.5 + f32::from(scale_byte >> 4)) * 0.25,
            ];
            for l in 0..4usize {
                let dl = db[l / 2];
                let qs_byte = qs[ib32 * 4 + l];
                let qh_byte = qh[ib32];
                let grid_index =
                    usize::from(qs_byte) | ((usize::from(qh_byte) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[grid_index].to_le_bytes();
                let sign_byte = signs[ib32 * 4 + l];
                for j in 0..8 {
                    let sign = if sign_byte & KMASK_IQ2XS[j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y.push(dl * f32::from(grid[j]) * sign);
                }
            }
        }
    }
    Ok(y)
}

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)] // verbatim codebook from ggml-common.h, not meant to be grouped
const IQ2S_GRID: [u64; 1024] = [
    0x0808080808080808u64, 0x080808080808082bu64, 0x0808080808081919u64, 0x0808080808082b08u64,
    0x0808080808082b2bu64, 0x0808080808190819u64, 0x0808080808191908u64, 0x080808080819192bu64,
    0x0808080808192b19u64, 0x08080808082b0808u64, 0x08080808082b082bu64, 0x08080808082b1919u64,
    0x08080808082b2b08u64, 0x0808080819080819u64, 0x0808080819081908u64, 0x080808081908192bu64,
    0x0808080819082b19u64, 0x0808080819190808u64, 0x080808081919082bu64, 0x0808080819191919u64,
    0x0808080819192b08u64, 0x08080808192b0819u64, 0x08080808192b1908u64, 0x08080808192b192bu64,
    0x08080808192b2b19u64, 0x080808082b080808u64, 0x080808082b08082bu64, 0x080808082b081919u64,
    0x080808082b082b08u64, 0x080808082b190819u64, 0x080808082b191908u64, 0x080808082b2b0808u64,
    0x080808082b2b1919u64, 0x080808082b2b2b2bu64, 0x0808081908080819u64, 0x0808081908081908u64,
    0x080808190808192bu64, 0x0808081908082b19u64, 0x0808081908190808u64, 0x080808190819082bu64,
    0x0808081908191919u64, 0x0808081908192b08u64, 0x08080819082b0819u64, 0x08080819082b1908u64,
    0x0808081919080808u64, 0x080808191908082bu64, 0x0808081919081919u64, 0x0808081919082b08u64,
    0x0808081919190819u64, 0x0808081919191908u64, 0x080808191919192bu64, 0x0808081919192b19u64,
    0x08080819192b0808u64, 0x08080819192b1919u64, 0x08080819192b2b08u64, 0x080808192b080819u64,
    0x080808192b081908u64, 0x080808192b190808u64, 0x080808192b19082bu64, 0x080808192b191919u64,
    0x080808192b2b0819u64, 0x080808192b2b1908u64, 0x0808082b08080808u64, 0x0808082b0808082bu64,
    0x0808082b08081919u64, 0x0808082b08082b08u64, 0x0808082b08190819u64, 0x0808082b08191908u64,
    0x0808082b082b0808u64, 0x0808082b082b2b2bu64, 0x0808082b19080819u64, 0x0808082b19081908u64,
    0x0808082b1908192bu64, 0x0808082b19082b19u64, 0x0808082b19190808u64, 0x0808082b19191919u64,
    0x0808082b2b080808u64, 0x0808082b2b081919u64, 0x0808082b2b082b2bu64, 0x0808082b2b191908u64,
    0x0808082b2b2b082bu64, 0x0808190808080819u64, 0x0808190808081908u64, 0x080819080808192bu64,
    0x0808190808082b19u64, 0x0808190808190808u64, 0x080819080819082bu64, 0x0808190808191919u64,
    0x0808190808192b08u64, 0x08081908082b0819u64, 0x08081908082b1908u64, 0x08081908082b192bu64,
    0x08081908082b2b19u64, 0x0808190819080808u64, 0x080819081908082bu64, 0x0808190819081919u64,
    0x0808190819082b08u64, 0x0808190819082b2bu64, 0x0808190819190819u64, 0x0808190819191908u64,
    0x080819081919192bu64, 0x0808190819192b19u64, 0x08081908192b0808u64, 0x08081908192b082bu64,
    0x08081908192b1919u64, 0x080819082b080819u64, 0x080819082b081908u64, 0x080819082b08192bu64,
    0x080819082b082b19u64, 0x080819082b190808u64, 0x080819082b191919u64, 0x080819082b192b08u64,
    0x080819082b2b0819u64, 0x080819082b2b1908u64, 0x0808191908080808u64, 0x080819190808082bu64,
    0x0808191908081919u64, 0x0808191908082b08u64, 0x0808191908082b2bu64, 0x0808191908190819u64,
    0x0808191908191908u64, 0x080819190819192bu64, 0x0808191908192b19u64, 0x08081919082b0808u64,
    0x08081919082b1919u64, 0x08081919082b2b08u64, 0x0808191919080819u64, 0x0808191919081908u64,
    0x080819191908192bu64, 0x0808191919082b19u64, 0x0808191919190808u64, 0x080819191919082bu64,
    0x0808191919191919u64, 0x0808191919192b08u64, 0x08081919192b0819u64, 0x08081919192b1908u64,
    0x080819192b080808u64, 0x080819192b08082bu64, 0x080819192b081919u64, 0x080819192b082b08u64,
    0x080819192b190819u64, 0x080819192b191908u64, 0x080819192b2b0808u64, 0x0808192b08080819u64,
    0x0808192b08081908u64, 0x0808192b0808192bu64, 0x0808192b08082b19u64, 0x0808192b08190808u64,
    0x0808192b08191919u64, 0x0808192b19080808u64, 0x0808192b19081919u64, 0x0808192b19082b08u64,
    0x0808192b19190819u64, 0x0808192b19191908u64, 0x0808192b192b0808u64, 0x0808192b2b080819u64,
    0x0808192b2b081908u64, 0x0808192b2b190808u64, 0x08082b0808080808u64, 0x08082b080808082bu64,
    0x08082b0808081919u64, 0x08082b0808082b08u64, 0x08082b0808190819u64, 0x08082b0808191908u64,
    0x08082b080819192bu64, 0x08082b0808192b19u64, 0x08082b08082b0808u64, 0x08082b08082b1919u64,
    0x08082b08082b2b2bu64, 0x08082b0819080819u64, 0x08082b0819081908u64, 0x08082b081908192bu64,
    0x08082b0819082b19u64, 0x08082b0819190808u64, 0x08082b081919082bu64, 0x08082b0819191919u64,
    0x08082b0819192b08u64, 0x08082b08192b0819u64, 0x08082b08192b1908u64, 0x08082b082b080808u64,
    0x08082b082b081919u64, 0x08082b082b191908u64, 0x08082b082b2b2b2bu64, 0x08082b1908080819u64,
    0x08082b1908081908u64, 0x08082b1908190808u64, 0x08082b190819082bu64, 0x08082b1908191919u64,
    0x08082b1908192b08u64, 0x08082b19082b0819u64, 0x08082b1919080808u64, 0x08082b1919081919u64,
    0x08082b1919082b08u64, 0x08082b1919190819u64, 0x08082b1919191908u64, 0x08082b19192b0808u64,
    0x08082b192b080819u64, 0x08082b192b190808u64, 0x08082b2b08080808u64, 0x08082b2b08190819u64,
    0x08082b2b08191908u64, 0x08082b2b082b082bu64, 0x08082b2b082b2b08u64, 0x08082b2b082b2b2bu64,
    0x08082b2b19190808u64, 0x08082b2b2b192b19u64, 0x0819080808080819u64, 0x0819080808081908u64,
    0x081908080808192bu64, 0x0819080808082b19u64, 0x0819080808190808u64, 0x081908080819082bu64,
    0x0819080808191919u64, 0x0819080808192b08u64, 0x08190808082b0819u64, 0x08190808082b1908u64,
    0x08190808082b192bu64, 0x0819080819080808u64, 0x081908081908082bu64, 0x0819080819081919u64,
    0x0819080819082b08u64, 0x0819080819190819u64, 0x0819080819191908u64, 0x081908081919192bu64,
    0x0819080819192b19u64, 0x08190808192b0808u64, 0x08190808192b082bu64, 0x08190808192b1919u64,
    0x08190808192b2b08u64, 0x081908082b080819u64, 0x081908082b081908u64, 0x081908082b08192bu64,
    0x081908082b190808u64, 0x081908082b191919u64, 0x081908082b192b08u64, 0x081908082b2b0819u64,
    0x081908082b2b1908u64, 0x0819081908080808u64, 0x081908190808082bu64, 0x0819081908081919u64,
    0x0819081908082b08u64, 0x0819081908082b2bu64, 0x0819081908190819u64, 0x0819081908191908u64,
    0x081908190819192bu64, 0x0819081908192b19u64, 0x08190819082b0808u64, 0x08190819082b082bu64,
    0x08190819082b1919u64, 0x08190819082b2b08u64, 0x0819081919080819u64, 0x0819081919081908u64,
    0x081908191908192bu64, 0x0819081919082b19u64, 0x0819081919190808u64, 0x081908191919082bu64,
    0x0819081919191919u64, 0x0819081919192b08u64, 0x08190819192b0819u64, 0x08190819192b1908u64,
    0x081908192b080808u64, 0x081908192b08082bu64, 0x081908192b081919u64, 0x081908192b082b08u64,
    0x081908192b190819u64, 0x081908192b191908u64, 0x0819082b08080819u64, 0x0819082b08081908u64,
    0x0819082b08082b19u64, 0x0819082b08190808u64, 0x0819082b08191919u64, 0x0819082b082b0819u64,
    0x0819082b082b1908u64, 0x0819082b19080808u64, 0x0819082b19081919u64, 0x0819082b19190819u64,
    0x0819082b19191908u64, 0x0819082b2b080819u64, 0x0819082b2b081908u64, 0x0819082b2b190808u64,
    0x0819190808080808u64, 0x081919080808082bu64, 0x0819190808081919u64, 0x0819190808082b08u64,
    0x0819190808190819u64, 0x0819190808191908u64, 0x081919080819192bu64, 0x0819190808192b19u64,
    0x08191908082b0808u64, 0x08191908082b1919u64, 0x08191908082b2b08u64, 0x0819190819080819u64,
    0x0819190819081908u64, 0x081919081908192bu64, 0x0819190819082b19u64, 0x0819190819190808u64,
    0x081919081919082bu64, 0x0819190819191919u64, 0x0819190819192b08u64, 0x08191908192b0819u64,
    0x08191908192b1908u64, 0x081919082b080808u64, 0x081919082b08082bu64, 0x081919082b081919u64,
    0x081919082b082b08u64, 0x081919082b190819u64, 0x081919082b191908u64, 0x081919082b2b0808u64,
    0x0819191908080819u64, 0x0819191908081908u64, 0x081919190808192bu64, 0x0819191908082b19u64,
    0x0819191908190808u64, 0x081919190819082bu64, 0x0819191908191919u64, 0x0819191908192b08u64,
    0x08191919082b0819u64, 0x08191919082b1908u64, 0x0819191919080808u64, 0x081919191908082bu64,
    0x0819191919081919u64, 0x0819191919082b08u64, 0x0819191919190819u64, 0x0819191919191908u64,
    0x08191919192b0808u64, 0x081919192b080819u64, 0x081919192b081908u64, 0x081919192b190808u64,
    0x0819192b08080808u64, 0x0819192b08081919u64, 0x0819192b08082b08u64, 0x0819192b08190819u64,
    0x0819192b08191908u64, 0x0819192b082b0808u64, 0x0819192b19080819u64, 0x0819192b19081908u64,
    0x0819192b19190808u64, 0x0819192b2b080808u64, 0x0819192b2b2b2b2bu64, 0x08192b0808080819u64,
    0x08192b0808081908u64, 0x08192b080808192bu64, 0x08192b0808082b19u64, 0x08192b0808190808u64,
    0x08192b0808191919u64, 0x08192b0808192b08u64, 0x08192b08082b0819u64, 0x08192b0819080808u64,
    0x08192b081908082bu64, 0x08192b0819081919u64, 0x08192b0819082b08u64, 0x08192b0819190819u64,
    0x08192b0819191908u64, 0x08192b08192b0808u64, 0x08192b082b080819u64, 0x08192b082b081908u64,
    0x08192b1908080808u64, 0x08192b190808082bu64, 0x08192b1908081919u64, 0x08192b1908082b08u64,
    0x08192b1908190819u64, 0x08192b1908191908u64, 0x08192b19082b0808u64, 0x08192b1919080819u64,
    0x08192b1919081908u64, 0x08192b1919190808u64, 0x08192b19192b2b19u64, 0x08192b192b2b082bu64,
    0x08192b2b08081908u64, 0x08192b2b08190808u64, 0x08192b2b19080808u64, 0x08192b2b1919192bu64,
    0x082b080808080808u64, 0x082b08080808082bu64, 0x082b080808081919u64, 0x082b080808082b08u64,
    0x082b080808190819u64, 0x082b080808191908u64, 0x082b08080819192bu64, 0x082b080808192b19u64,
    0x082b0808082b0808u64, 0x082b0808082b1919u64, 0x082b0808082b2b2bu64, 0x082b080819080819u64,
    0x082b080819081908u64, 0x082b080819190808u64, 0x082b08081919082bu64, 0x082b080819191919u64,
    0x082b0808192b1908u64, 0x082b08082b080808u64, 0x082b08082b082b2bu64, 0x082b08082b191908u64,
    0x082b08082b2b2b2bu64, 0x082b081908080819u64, 0x082b081908081908u64, 0x082b081908190808u64,
    0x082b08190819082bu64, 0x082b081908191919u64, 0x082b0819082b0819u64, 0x082b081919080808u64,
    0x082b08191908082bu64, 0x082b081919081919u64, 0x082b081919190819u64, 0x082b081919191908u64,
    0x082b0819192b0808u64, 0x082b08192b080819u64, 0x082b08192b081908u64, 0x082b08192b190808u64,
    0x082b082b08080808u64, 0x082b082b08082b2bu64, 0x082b082b082b082bu64, 0x082b082b082b2b08u64,
    0x082b082b082b2b2bu64, 0x082b082b19081908u64, 0x082b082b19190808u64, 0x082b082b2b082b08u64,
    0x082b082b2b082b2bu64, 0x082b082b2b2b2b08u64, 0x082b190808080819u64, 0x082b190808081908u64,
    0x082b19080808192bu64, 0x082b190808082b19u64, 0x082b190808190808u64, 0x082b190808191919u64,
    0x082b190808192b08u64, 0x082b1908082b0819u64, 0x082b1908082b1908u64, 0x082b190819080808u64,
    0x082b19081908082bu64, 0x082b190819081919u64, 0x082b190819082b08u64, 0x082b190819190819u64,
    0x082b190819191908u64, 0x082b1908192b0808u64, 0x082b19082b080819u64, 0x082b19082b081908u64,
    0x082b19082b190808u64, 0x082b191908080808u64, 0x082b191908081919u64, 0x082b191908082b08u64,
    0x082b191908190819u64, 0x082b191908191908u64, 0x082b1919082b0808u64, 0x082b191919080819u64,
    0x082b191919081908u64, 0x082b191919190808u64, 0x082b1919192b192bu64, 0x082b19192b080808u64,
    0x082b192b08080819u64, 0x082b192b08081908u64, 0x082b192b08190808u64, 0x082b192b19080808u64,
    0x082b192b19192b19u64, 0x082b2b0808080808u64, 0x082b2b0808081919u64, 0x082b2b0808190819u64,
    0x082b2b0808191908u64, 0x082b2b0819080819u64, 0x082b2b0819081908u64, 0x082b2b0819190808u64,
    0x082b2b082b082b2bu64, 0x082b2b082b2b2b2bu64, 0x082b2b1908080819u64, 0x082b2b1908081908u64,
    0x082b2b1908190808u64, 0x082b2b192b191919u64, 0x082b2b2b08082b2bu64, 0x082b2b2b082b082bu64,
    0x082b2b2b192b1908u64, 0x082b2b2b2b082b08u64, 0x082b2b2b2b082b2bu64, 0x1908080808080819u64,
    0x1908080808081908u64, 0x190808080808192bu64, 0x1908080808082b19u64, 0x1908080808190808u64,
    0x190808080819082bu64, 0x1908080808191919u64, 0x1908080808192b08u64, 0x1908080808192b2bu64,
    0x19080808082b0819u64, 0x19080808082b1908u64, 0x19080808082b192bu64, 0x1908080819080808u64,
    0x190808081908082bu64, 0x1908080819081919u64, 0x1908080819082b08u64, 0x1908080819082b2bu64,
    0x1908080819190819u64, 0x1908080819191908u64, 0x190808081919192bu64, 0x1908080819192b19u64,
    0x19080808192b0808u64, 0x19080808192b082bu64, 0x19080808192b1919u64, 0x190808082b080819u64,
    0x190808082b081908u64, 0x190808082b190808u64, 0x190808082b191919u64, 0x190808082b192b08u64,
    0x190808082b2b0819u64, 0x190808082b2b1908u64, 0x1908081908080808u64, 0x190808190808082bu64,
    0x1908081908081919u64, 0x1908081908082b08u64, 0x1908081908190819u64, 0x1908081908191908u64,
    0x190808190819192bu64, 0x1908081908192b19u64, 0x19080819082b0808u64, 0x19080819082b082bu64,
    0x19080819082b1919u64, 0x1908081919080819u64, 0x1908081919081908u64, 0x190808191908192bu64,
    0x1908081919082b19u64, 0x1908081919190808u64, 0x190808191919082bu64, 0x1908081919191919u64,
    0x1908081919192b08u64, 0x19080819192b0819u64, 0x19080819192b1908u64, 0x190808192b080808u64,
    0x190808192b08082bu64, 0x190808192b081919u64, 0x190808192b082b08u64, 0x190808192b190819u64,
    0x190808192b191908u64, 0x190808192b2b0808u64, 0x1908082b08080819u64, 0x1908082b08081908u64,
    0x1908082b08190808u64, 0x1908082b0819082bu64, 0x1908082b08191919u64, 0x1908082b08192b08u64,
    0x1908082b082b1908u64, 0x1908082b19080808u64, 0x1908082b19081919u64, 0x1908082b19082b08u64,
    0x1908082b19190819u64, 0x1908082b19191908u64, 0x1908082b192b0808u64, 0x1908082b2b080819u64,
    0x1908082b2b081908u64, 0x1908190808080808u64, 0x190819080808082bu64, 0x1908190808081919u64,
    0x1908190808082b08u64, 0x1908190808082b2bu64, 0x1908190808190819u64, 0x1908190808191908u64,
    0x190819080819192bu64, 0x1908190808192b19u64, 0x19081908082b0808u64, 0x19081908082b082bu64,
    0x19081908082b1919u64, 0x19081908082b2b08u64, 0x1908190819080819u64, 0x1908190819081908u64,
    0x190819081908192bu64, 0x1908190819082b19u64, 0x1908190819190808u64, 0x190819081919082bu64,
    0x1908190819191919u64, 0x1908190819192b08u64, 0x19081908192b0819u64, 0x19081908192b1908u64,
    0x190819082b080808u64, 0x190819082b08082bu64, 0x190819082b081919u64, 0x190819082b082b08u64,
    0x190819082b190819u64, 0x190819082b191908u64, 0x190819082b2b0808u64, 0x1908191908080819u64,
    0x1908191908081908u64, 0x190819190808192bu64, 0x1908191908082b19u64, 0x1908191908190808u64,
    0x190819190819082bu64, 0x1908191908191919u64, 0x1908191908192b08u64, 0x19081919082b0819u64,
    0x19081919082b1908u64, 0x1908191919080808u64, 0x190819191908082bu64, 0x1908191919081919u64,
    0x1908191919082b08u64, 0x1908191919190819u64, 0x1908191919191908u64, 0x19081919192b0808u64,
    0x19081919192b2b2bu64, 0x190819192b080819u64, 0x190819192b081908u64, 0x190819192b190808u64,
    0x1908192b08080808u64, 0x1908192b0808082bu64, 0x1908192b08081919u64, 0x1908192b08082b08u64,
    0x1908192b08190819u64, 0x1908192b08191908u64, 0x1908192b082b0808u64, 0x1908192b19080819u64,
    0x1908192b19081908u64, 0x1908192b19190808u64, 0x1908192b2b080808u64, 0x1908192b2b2b1919u64,
    0x19082b0808080819u64, 0x19082b0808081908u64, 0x19082b0808082b19u64, 0x19082b0808190808u64,
    0x19082b080819082bu64, 0x19082b0808191919u64, 0x19082b0808192b08u64, 0x19082b08082b0819u64,
    0x19082b08082b1908u64, 0x19082b0819080808u64, 0x19082b081908082bu64, 0x19082b0819081919u64,
    0x19082b0819082b08u64, 0x19082b0819190819u64, 0x19082b0819191908u64, 0x19082b08192b0808u64,
    0x19082b082b081908u64, 0x19082b082b190808u64, 0x19082b1908080808u64, 0x19082b190808082bu64,
    0x19082b1908081919u64, 0x19082b1908082b08u64, 0x19082b1908190819u64, 0x19082b1908191908u64,
    0x19082b19082b0808u64, 0x19082b1919080819u64, 0x19082b1919081908u64, 0x19082b1919190808u64,
    0x19082b192b080808u64, 0x19082b192b19192bu64, 0x19082b2b08080819u64, 0x19082b2b08081908u64,
    0x19082b2b08190808u64, 0x19082b2b19080808u64, 0x1919080808080808u64, 0x191908080808082bu64,
    0x1919080808081919u64, 0x1919080808082b08u64, 0x1919080808190819u64, 0x1919080808191908u64,
    0x191908080819192bu64, 0x1919080808192b19u64, 0x19190808082b0808u64, 0x19190808082b082bu64,
    0x19190808082b1919u64, 0x19190808082b2b08u64, 0x1919080819080819u64, 0x1919080819081908u64,
    0x191908081908192bu64, 0x1919080819082b19u64, 0x1919080819190808u64, 0x191908081919082bu64,
    0x1919080819191919u64, 0x1919080819192b08u64, 0x19190808192b0819u64, 0x19190808192b1908u64,
    0x191908082b080808u64, 0x191908082b08082bu64, 0x191908082b081919u64, 0x191908082b082b08u64,
    0x191908082b190819u64, 0x191908082b191908u64, 0x1919081908080819u64, 0x1919081908081908u64,
    0x191908190808192bu64, 0x1919081908082b19u64, 0x1919081908190808u64, 0x191908190819082bu64,
    0x1919081908191919u64, 0x1919081908192b08u64, 0x19190819082b0819u64, 0x19190819082b1908u64,
    0x1919081919080808u64, 0x191908191908082bu64, 0x1919081919081919u64, 0x1919081919082b08u64,
    0x1919081919190819u64, 0x1919081919191908u64, 0x19190819192b0808u64, 0x191908192b080819u64,
    0x191908192b081908u64, 0x191908192b190808u64, 0x1919082b08080808u64, 0x1919082b08081919u64,
    0x1919082b08082b08u64, 0x1919082b08190819u64, 0x1919082b08191908u64, 0x1919082b082b0808u64,
    0x1919082b19080819u64, 0x1919082b19081908u64, 0x1919082b19190808u64, 0x1919082b192b2b19u64,
    0x1919082b2b080808u64, 0x1919190808080819u64, 0x1919190808081908u64, 0x191919080808192bu64,
    0x1919190808082b19u64, 0x1919190808190808u64, 0x191919080819082bu64, 0x1919190808191919u64,
    0x1919190808192b08u64, 0x19191908082b0819u64, 0x19191908082b1908u64, 0x1919190819080808u64,
    0x191919081908082bu64, 0x1919190819081919u64, 0x1919190819082b08u64, 0x1919190819190819u64,
    0x1919190819191908u64, 0x19191908192b0808u64, 0x191919082b080819u64, 0x191919082b081908u64,
    0x191919082b190808u64, 0x1919191908080808u64, 0x191919190808082bu64, 0x1919191908081919u64,
    0x1919191908082b08u64, 0x1919191908190819u64, 0x1919191908191908u64, 0x19191919082b0808u64,
    0x1919191919080819u64, 0x1919191919081908u64, 0x1919191919190808u64, 0x191919192b080808u64,
    0x1919192b08080819u64, 0x1919192b08081908u64, 0x1919192b08190808u64, 0x1919192b082b192bu64,
    0x1919192b19080808u64, 0x19192b0808080808u64, 0x19192b080808082bu64, 0x19192b0808081919u64,
    0x19192b0808082b08u64, 0x19192b0808190819u64, 0x19192b0808191908u64, 0x19192b08082b0808u64,
    0x19192b0819080819u64, 0x19192b0819081908u64, 0x19192b0819190808u64, 0x19192b0819192b2bu64,
    0x19192b082b080808u64, 0x19192b1908080819u64, 0x19192b1908081908u64, 0x19192b1908190808u64,
    0x19192b1919080808u64, 0x19192b2b08080808u64, 0x19192b2b08192b19u64, 0x19192b2b2b081919u64,
    0x19192b2b2b2b2b08u64, 0x192b080808080819u64, 0x192b080808081908u64, 0x192b08080808192bu64,
    0x192b080808190808u64, 0x192b08080819082bu64, 0x192b080808191919u64, 0x192b080808192b08u64,
    0x192b0808082b0819u64, 0x192b0808082b1908u64, 0x192b080819080808u64, 0x192b080819081919u64,
    0x192b080819082b08u64, 0x192b080819190819u64, 0x192b080819191908u64, 0x192b0808192b0808u64,
    0x192b08082b081908u64, 0x192b08082b190808u64, 0x192b081908080808u64, 0x192b08190808082bu64,
    0x192b081908081919u64, 0x192b081908082b08u64, 0x192b081908190819u64, 0x192b081908191908u64,
    0x192b0819082b0808u64, 0x192b081919080819u64, 0x192b081919081908u64, 0x192b081919190808u64,
    0x192b08192b080808u64, 0x192b08192b192b19u64, 0x192b082b08081908u64, 0x192b082b08190808u64,
    0x192b082b19080808u64, 0x192b082b1919192bu64, 0x192b082b2b2b0819u64, 0x192b190808080808u64,
    0x192b190808081919u64, 0x192b190808082b08u64, 0x192b190808190819u64, 0x192b190808191908u64,
    0x192b1908082b0808u64, 0x192b190819080819u64, 0x192b190819081908u64, 0x192b190819190808u64,
    0x192b19082b080808u64, 0x192b191908080819u64, 0x192b191908081908u64, 0x192b191908190808u64,
    0x192b191919080808u64, 0x192b191919082b2bu64, 0x192b1919192b2b08u64, 0x192b19192b19082bu64,
    0x192b192b08080808u64, 0x192b192b2b191908u64, 0x192b2b0808080819u64, 0x192b2b0808081908u64,
    0x192b2b0808190808u64, 0x192b2b08192b1919u64, 0x192b2b082b192b08u64, 0x192b2b1908080808u64,
    0x192b2b19082b2b2bu64, 0x192b2b2b1908082bu64, 0x192b2b2b2b2b0819u64, 0x2b08080808080808u64,
    0x2b0808080808082bu64, 0x2b08080808081919u64, 0x2b08080808082b08u64, 0x2b08080808190819u64,
    0x2b08080808191908u64, 0x2b08080808192b19u64, 0x2b080808082b0808u64, 0x2b080808082b1919u64,
    0x2b08080819080819u64, 0x2b08080819081908u64, 0x2b08080819190808u64, 0x2b0808081919082bu64,
    0x2b08080819191919u64, 0x2b08080819192b08u64, 0x2b080808192b0819u64, 0x2b0808082b080808u64,
    0x2b0808082b081919u64, 0x2b0808082b190819u64, 0x2b0808082b191908u64, 0x2b08081908080819u64,
    0x2b08081908081908u64, 0x2b08081908082b19u64, 0x2b08081908190808u64, 0x2b0808190819082bu64,
    0x2b08081908191919u64, 0x2b08081908192b08u64, 0x2b080819082b0819u64, 0x2b080819082b1908u64,
    0x2b08081919080808u64, 0x2b0808191908082bu64, 0x2b08081919081919u64, 0x2b08081919082b08u64,
    0x2b08081919190819u64, 0x2b08081919191908u64, 0x2b0808192b080819u64, 0x2b0808192b081908u64,
    0x2b0808192b190808u64, 0x2b0808192b2b2b19u64, 0x2b08082b08080808u64, 0x2b08082b08081919u64,
    0x2b08082b08082b2bu64, 0x2b08082b08190819u64, 0x2b08082b08191908u64, 0x2b08082b19080819u64,
    0x2b08082b19081908u64, 0x2b08082b19190808u64, 0x2b08190808080819u64, 0x2b08190808081908u64,
    0x2b0819080808192bu64, 0x2b08190808082b19u64, 0x2b08190808190808u64, 0x2b0819080819082bu64,
    0x2b08190808191919u64, 0x2b08190808192b08u64, 0x2b081908082b0819u64, 0x2b08190819080808u64,
    0x2b0819081908082bu64, 0x2b08190819081919u64, 0x2b08190819082b08u64, 0x2b08190819190819u64,
    0x2b08190819191908u64, 0x2b081908192b0808u64, 0x2b0819082b080819u64, 0x2b0819082b081908u64,
    0x2b0819082b190808u64, 0x2b08191908080808u64, 0x2b0819190808082bu64, 0x2b08191908081919u64,
    0x2b08191908082b08u64, 0x2b08191908190819u64, 0x2b08191908191908u64, 0x2b081919082b0808u64,
    0x2b08191919080819u64, 0x2b08191919081908u64, 0x2b08191919190808u64, 0x2b0819192b080808u64,
    0x2b0819192b082b2bu64, 0x2b08192b08080819u64, 0x2b08192b08081908u64, 0x2b08192b08190808u64,
    0x2b08192b082b2b19u64, 0x2b08192b19080808u64, 0x2b082b0808080808u64, 0x2b082b0808081919u64,
    0x2b082b0808190819u64, 0x2b082b0808191908u64, 0x2b082b0819080819u64, 0x2b082b0819081908u64,
    0x2b082b0819190808u64, 0x2b082b082b2b082bu64, 0x2b082b1908080819u64, 0x2b082b1908081908u64,
    0x2b082b1919080808u64, 0x2b082b19192b1919u64, 0x2b082b2b082b082bu64, 0x2b082b2b19192b08u64,
    0x2b082b2b19192b2bu64, 0x2b082b2b2b08082bu64, 0x2b082b2b2b2b082bu64, 0x2b19080808080819u64,
    0x2b19080808081908u64, 0x2b19080808082b19u64, 0x2b19080808190808u64, 0x2b1908080819082bu64,
    0x2b19080808191919u64, 0x2b19080808192b08u64, 0x2b190808082b1908u64, 0x2b19080819080808u64,
    0x2b1908081908082bu64, 0x2b19080819081919u64, 0x2b19080819082b08u64, 0x2b19080819190819u64,
    0x2b19080819191908u64, 0x2b190808192b0808u64, 0x2b1908082b080819u64, 0x2b1908082b081908u64,
    0x2b1908082b190808u64, 0x2b19081908080808u64, 0x2b19081908081919u64, 0x2b19081908190819u64,
    0x2b19081908191908u64, 0x2b19081919080819u64, 0x2b19081919081908u64, 0x2b19081919190808u64,
    0x2b19081919192b2bu64, 0x2b19082b08080819u64, 0x2b19082b08081908u64, 0x2b19082b08190808u64,
    0x2b19082b19080808u64, 0x2b19082b2b2b192bu64, 0x2b19190808080808u64, 0x2b1919080808082bu64,
    0x2b19190808081919u64, 0x2b19190808082b08u64, 0x2b19190808190819u64, 0x2b19190808191908u64,
    0x2b191908082b0808u64, 0x2b19190819080819u64, 0x2b19190819081908u64, 0x2b19190819190808u64,
    0x2b1919082b080808u64, 0x2b1919082b19192bu64, 0x2b19191908080819u64, 0x2b19191908081908u64,
    0x2b19191908190808u64, 0x2b19191919080808u64, 0x2b1919192b192b08u64, 0x2b1919192b2b0819u64,
    0x2b19192b08080808u64, 0x2b19192b1908192bu64, 0x2b19192b192b1908u64, 0x2b192b0808080819u64,
    0x2b192b0808081908u64, 0x2b192b0808190808u64, 0x2b192b08082b192bu64, 0x2b192b0819080808u64,
    0x2b192b082b2b2b19u64, 0x2b192b1908080808u64, 0x2b192b1919082b19u64, 0x2b192b191919082bu64,
    0x2b192b2b2b190808u64, 0x2b2b080808080808u64, 0x2b2b080808081919u64, 0x2b2b080808082b2bu64,
    0x2b2b080808191908u64, 0x2b2b0808082b082bu64, 0x2b2b0808082b2b2bu64, 0x2b2b080819080819u64,
    0x2b2b080819081908u64, 0x2b2b080819190808u64, 0x2b2b08082b2b082bu64, 0x2b2b08082b2b2b2bu64,
    0x2b2b081919080808u64, 0x2b2b0819192b1919u64, 0x2b2b082b0808082bu64, 0x2b2b082b08082b2bu64,
    0x2b2b082b082b082bu64, 0x2b2b082b082b2b08u64, 0x2b2b082b082b2b2bu64, 0x2b2b082b2b08082bu64,
    0x2b2b082b2b082b08u64, 0x2b2b082b2b082b2bu64, 0x2b2b082b2b2b2b08u64, 0x2b2b190808080819u64,
    0x2b2b190808081908u64, 0x2b2b190808190808u64, 0x2b2b190819080808u64, 0x2b2b19082b082b19u64,
    0x2b2b19082b2b1908u64, 0x2b2b191908080808u64, 0x2b2b191908192b19u64, 0x2b2b192b19190819u64,
    0x2b2b2b0808082b2bu64, 0x2b2b2b08082b2b08u64, 0x2b2b2b082b2b082bu64, 0x2b2b2b1919191908u64,
    0x2b2b2b192b08192bu64, 0x2b2b2b2b08082b08u64, 0x2b2b2b2b08082b2bu64, 0x2b2b2b2b082b0808u64,
    0x2b2b2b2b082b082bu64, 0x2b2b2b2b082b2b08u64, 0x2b2b2b2b2b082b08u64, 0x2b2b2b2b2b2b2b2bu64,
];

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)] // verbatim codebook from ggml-common.h, not meant to be grouped
const IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)] // verbatim codebook from ggml-common.h, not meant to be grouped
const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808u64, 0x080808080808082bu64, 0x0808080808081919u64, 0x0808080808082b08u64,
    0x0808080808082b2bu64, 0x0808080808190819u64, 0x0808080808191908u64, 0x08080808082b0808u64,
    0x08080808082b082bu64, 0x08080808082b2b08u64, 0x08080808082b2b2bu64, 0x0808080819080819u64,
    0x0808080819081908u64, 0x0808080819190808u64, 0x0808080819192b08u64, 0x08080808192b0819u64,
    0x08080808192b1908u64, 0x080808082b080808u64, 0x080808082b08082bu64, 0x080808082b082b2bu64,
    0x080808082b2b082bu64, 0x0808081908080819u64, 0x0808081908081908u64, 0x0808081908190808u64,
    0x0808081908191919u64, 0x0808081919080808u64, 0x080808192b081908u64, 0x080808192b192b08u64,
    0x0808082b08080808u64, 0x0808082b0808082bu64, 0x0808082b082b082bu64, 0x0808082b2b08082bu64,
    0x0808190808080819u64, 0x0808190808081908u64, 0x0808190808190808u64, 0x08081908082b0819u64,
    0x08081908082b1908u64, 0x0808190819080808u64, 0x080819081908082bu64, 0x0808190819082b08u64,
    0x08081908192b0808u64, 0x080819082b080819u64, 0x080819082b081908u64, 0x080819082b190808u64,
    0x080819082b2b1908u64, 0x0808191908080808u64, 0x080819190808082bu64, 0x0808191908082b08u64,
    0x08081919082b0808u64, 0x080819191908192bu64, 0x08081919192b2b19u64, 0x080819192b080808u64,
    0x080819192b190819u64, 0x0808192b08082b19u64, 0x0808192b08190808u64, 0x0808192b19080808u64,
    0x0808192b2b081908u64, 0x0808192b2b2b1908u64, 0x08082b0808080808u64, 0x08082b0808081919u64,
    0x08082b0808082b08u64, 0x08082b0808191908u64, 0x08082b08082b2b08u64, 0x08082b0819080819u64,
    0x08082b0819081908u64, 0x08082b0819190808u64, 0x08082b081919082bu64, 0x08082b082b082b08u64,
    0x08082b1908081908u64, 0x08082b1919080808u64, 0x08082b2b0808082bu64, 0x08082b2b08191908u64,
    0x0819080808080819u64, 0x0819080808081908u64, 0x0819080808190808u64, 0x08190808082b0819u64,
    0x0819080819080808u64, 0x08190808192b0808u64, 0x081908082b081908u64, 0x081908082b190808u64,
    0x081908082b191919u64, 0x0819081908080808u64, 0x0819081908082b08u64, 0x08190819082b0808u64,
    0x0819081919190808u64, 0x0819081919192b2bu64, 0x081908192b080808u64, 0x0819082b082b1908u64,
    0x0819082b19081919u64, 0x0819190808080808u64, 0x0819190808082b08u64, 0x08191908082b0808u64,
    0x08191908082b1919u64, 0x0819190819082b19u64, 0x081919082b080808u64, 0x0819191908192b08u64,
    0x08191919192b082bu64, 0x0819192b08080808u64, 0x0819192b0819192bu64, 0x08192b0808080819u64,
    0x08192b0808081908u64, 0x08192b0808190808u64, 0x08192b0819080808u64, 0x08192b082b080819u64,
    0x08192b1908080808u64, 0x08192b1908081919u64, 0x08192b192b2b0808u64, 0x08192b2b19190819u64,
    0x082b080808080808u64, 0x082b08080808082bu64, 0x082b080808082b2bu64, 0x082b080819081908u64,
    0x082b0808192b0819u64, 0x082b08082b080808u64, 0x082b08082b08082bu64, 0x082b0819082b2b19u64,
    0x082b081919082b08u64, 0x082b082b08080808u64, 0x082b082b0808082bu64, 0x082b190808080819u64,
    0x082b190808081908u64, 0x082b190808190808u64, 0x082b190819080808u64, 0x082b19081919192bu64,
    0x082b191908080808u64, 0x082b191919080819u64, 0x082b1919192b1908u64, 0x082b192b2b190808u64,
    0x082b2b0808082b08u64, 0x082b2b08082b0808u64, 0x082b2b082b191908u64, 0x082b2b2b19081908u64,
    0x1908080808080819u64, 0x1908080808081908u64, 0x1908080808190808u64, 0x1908080808192b08u64,
    0x19080808082b0819u64, 0x19080808082b1908u64, 0x1908080819080808u64, 0x1908080819082b08u64,
    0x190808081919192bu64, 0x19080808192b0808u64, 0x190808082b080819u64, 0x190808082b081908u64,
    0x190808082b190808u64, 0x1908081908080808u64, 0x19080819082b0808u64, 0x19080819192b0819u64,
    0x190808192b080808u64, 0x190808192b081919u64, 0x1908082b08080819u64, 0x1908082b08190808u64,
    0x1908082b19082b08u64, 0x1908082b1919192bu64, 0x1908082b192b2b08u64, 0x1908190808080808u64,
    0x1908190808082b08u64, 0x19081908082b0808u64, 0x190819082b080808u64, 0x190819082b192b19u64,
    0x190819190819082bu64, 0x19081919082b1908u64, 0x1908192b08080808u64, 0x19082b0808080819u64,
    0x19082b0808081908u64, 0x19082b0808190808u64, 0x19082b0819080808u64, 0x19082b0819081919u64,
    0x19082b1908080808u64, 0x19082b1919192b08u64, 0x19082b19192b0819u64, 0x19082b192b08082bu64,
    0x19082b2b19081919u64, 0x19082b2b2b190808u64, 0x1919080808080808u64, 0x1919080808082b08u64,
    0x1919080808190819u64, 0x1919080808192b19u64, 0x19190808082b0808u64, 0x191908082b080808u64,
    0x191908082b082b08u64, 0x1919081908081908u64, 0x191908191908082bu64, 0x191908192b2b1908u64,
    0x1919082b2b190819u64, 0x191919082b190808u64, 0x191919082b19082bu64, 0x1919191908082b2bu64,
    0x1919192b08080819u64, 0x1919192b19191908u64, 0x19192b0808080808u64, 0x19192b0808190819u64,
    0x19192b0808192b19u64, 0x19192b08192b1908u64, 0x19192b1919080808u64, 0x19192b2b08082b08u64,
    0x192b080808081908u64, 0x192b080808190808u64, 0x192b080819080808u64, 0x192b0808192b2b08u64,
    0x192b081908080808u64, 0x192b081919191919u64, 0x192b082b08192b08u64, 0x192b082b192b0808u64,
    0x192b190808080808u64, 0x192b190808081919u64, 0x192b191908190808u64, 0x192b19190819082bu64,
    0x192b19192b081908u64, 0x192b2b081908082bu64, 0x2b08080808080808u64, 0x2b0808080808082bu64,
    0x2b08080808082b2bu64, 0x2b08080819080819u64, 0x2b0808082b08082bu64, 0x2b08081908081908u64,
    0x2b08081908192b08u64, 0x2b08081919080808u64, 0x2b08082b08190819u64, 0x2b08190808080819u64,
    0x2b08190808081908u64, 0x2b08190808190808u64, 0x2b08190808191919u64, 0x2b08190819080808u64,
    0x2b081908192b0808u64, 0x2b08191908080808u64, 0x2b0819191908192bu64, 0x2b0819192b191908u64,
    0x2b08192b08082b19u64, 0x2b08192b19080808u64, 0x2b08192b192b0808u64, 0x2b082b080808082bu64,
    0x2b082b1908081908u64, 0x2b082b2b08190819u64, 0x2b19080808081908u64, 0x2b19080808190808u64,
    0x2b190808082b1908u64, 0x2b19080819080808u64, 0x2b1908082b2b0819u64, 0x2b1908190819192bu64,
    0x2b1908192b080808u64, 0x2b19082b19081919u64, 0x2b19190808080808u64, 0x2b191908082b082bu64,
    0x2b19190819081908u64, 0x2b19191919190819u64, 0x2b192b082b080819u64, 0x2b192b19082b0808u64,
    0x2b2b08080808082bu64, 0x2b2b080819190808u64, 0x2b2b08082b081919u64, 0x2b2b081908082b19u64,
    0x2b2b082b08080808u64, 0x2b2b190808192b08u64, 0x2b2b2b0819190808u64, 0x2b2b2b1908081908u64,
];

/// `block_iq1_s` on-disk size: 2 bytes `d` (fp16) + 32 bytes `qs`
/// (`QK_K/8`) + 16 bytes `qh` (`QK_K/32` packed `u16`s) — 50 bytes for 256
/// elements, ~1.5625 bits/weight.
const BLOCK_IQ1_S_SIZE: usize = 2 + 32 + 16;

/// Additive symmetry-breaking constant applied to every `IQ1_S` grid value
/// before scaling, sign selected per-sub-block by `qh`'s top bit. Verbatim
/// `IQ1S_DELTA` from `ggml-common.h`.
const IQ1S_DELTA: f32 = 0.125;

/// `IQ1_S`: ~1.5625 bits per weight. Each group of 8 weights is one entry
/// from a fixed 2048-point ternary codebook (`IQ1S_GRID`, every byte one of
/// `{-1, 0, 1}`), indexed by an 8-bit `qs` byte plus 3 high bits taken from
/// a per-32-element `qh` `u16`. That same `qh` word also carries the
/// sub-block's 3-bit scale (bits 12..14, mapped `2*v + 1` so it is always
/// odd) and a sign bit (bit 15) selecting `+IQ1S_DELTA`/`-IQ1S_DELTA`,
/// added to every grid value before the `d`/scale multiply. Unlike
/// `IQ2_XXS`/`IQ3_XXS`, there is no separate sign table: `qh` alone carries
/// per-sub-block (not per-weight) sign and scale.
///
/// Ported field-for-field, including the codebook, from
/// `dequantize_row_iq1_s` and `iq1s_grid` in llama.cpp/GGML.
fn dequantize_iq1_s(raw: &[u8], element_count: u64) -> Result<Vec<f32>, GgufError> {
    let element_count = usize::try_from(element_count).unwrap_or(0);
    if element_count % QK_K != 0 {
        return Err(GgufError::UnsupportedDequant(GgmlType::Iq1S));
    }
    let nb = element_count / QK_K;
    require_len(raw, nb * BLOCK_IQ1_S_SIZE)?;

    let mut y = Vec::with_capacity(element_count);
    for block in raw[..nb * BLOCK_IQ1_S_SIZE].chunks_exact(BLOCK_IQ1_S_SIZE) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..34];
        let qh_bytes = &block[34..50];

        for ib in 0..QK_K / 32 {
            let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
            #[allow(clippy::cast_precision_loss)] // (qh>>12)&7 is 0..7, exact in f32
            let dl = d * (2.0 * f32::from((qh >> 12) & 7) + 1.0);
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4usize {
                let grid_index =
                    usize::from(qs[ib * 4 + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
                let grid = IQ1S_GRID[grid_index].to_le_bytes();
                for &byte in &grid {
                    #[allow(clippy::cast_possible_wrap)]
                    // reinterpreting cast, matches C's (int8_t*) cast
                    let v = byte as i8;
                    y.push(dl * (f32::from(v) + delta));
                }
            }
        }
    }
    Ok(y)
}

/// 2048-entry ternary codebook (ever byte one of `{-1, 0, 1}` as `int8`,
/// packed 8 per `u64`) shared by `IQ1_S` and `IQ1_M`. Verbatim `iq1s_grid`
/// from `ggml-common.h` (`NGRID_IQ1S = 2048`), transcribed byte-for-byte —
/// not derivable from the format description alone.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)] // verbatim codebook from ggml-common.h, not meant to be grouped
const IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffffu64, 0xffffffffffffff01u64, 0xffffffffffff0000u64, 0xffffffffffff01ffu64,
    0xffffffffffff0101u64, 0xffffffffff00ff00u64, 0xffffffffff000000u64, 0xffffffffff01ffffu64,
    0xffffffffff01ff01u64, 0xffffffffff0101ffu64, 0xffffffffff010101u64, 0xffffffff00ff0000u64,
    0xffffffff0000ff00u64, 0xffffffff000000ffu64, 0xffffffff00000001u64, 0xffffffff00010000u64,
    0xffffffff01ffffffu64, 0xffffffff01ffff01u64, 0xffffffff01ff01ffu64, 0xffffffff01ff0101u64,
    0xffffffff01000000u64, 0xffffffff0101ffffu64, 0xffffffff0101ff01u64, 0xffffffff010101ffu64,
    0xffffffff01010101u64, 0xffffff00ffff00ffu64, 0xffffff00ffff0000u64, 0xffffff00ff00ff00u64,
    0xffffff00ff0000ffu64, 0xffffff00ff000001u64, 0xffffff00ff000100u64, 0xffffff00ff000101u64,
    0xffffff00ff010000u64, 0xffffff0000ffff00u64, 0xffffff0000ff0001u64, 0xffffff0000ff0100u64,
    0xffffff000000ff01u64, 0xffffff0000000000u64, 0xffffff0000000101u64, 0xffffff000001ff00u64,
    0xffffff00000100ffu64, 0xffffff0000010001u64, 0xffffff00000101ffu64, 0xffffff0001ff0000u64,
    0xffffff000100ff00u64, 0xffffff00010000ffu64, 0xffffff0001000001u64, 0xffffff0001010000u64,
    0xffffff01ffffffffu64, 0xffffff01ffffff01u64, 0xffffff01ffff01ffu64, 0xffffff01ffff0101u64,
    0xffffff01ff000000u64, 0xffffff01ff01ffffu64, 0xffffff01ff01ff01u64, 0xffffff01ff0101ffu64,
    0xffffff01ff010101u64, 0xffffff0100ff0000u64, 0xffffff010000ff00u64, 0xffffff0100000100u64,
    0xffffff01000100ffu64, 0xffffff0100010100u64, 0xffffff0101ffffffu64, 0xffffff0101ffff01u64,
    0xffffff0101ff01ffu64, 0xffffff0101ff0101u64, 0xffffff010100ff00u64, 0xffffff0101000000u64,
    0xffffff0101000100u64, 0xffffff010101ffffu64, 0xffffff010101ff01u64, 0xffffff01010101ffu64,
    0xffffff0101010101u64, 0xffff00ffff00ff00u64, 0xffff00ffff0000ffu64, 0xffff00ffff000001u64,
    0xffff00ffff010000u64, 0xffff00ff00ffff00u64, 0xffff00ff00ff0100u64, 0xffff00ff00000000u64,
    0xffff00ff00000101u64, 0xffff00ff000100ffu64, 0xffff00ff00010000u64, 0xffff00ff0100ff00u64,
    0xffff00ff01000100u64, 0xffff00ff01010000u64, 0xffff0000ffffff00u64, 0xffff0000ffff00ffu64,
    0xffff0000ffff0000u64, 0xffff0000ffff0001u64, 0xffff0000ff000000u64, 0xffff0000ff0001ffu64,
    0xffff0000ff000101u64, 0xffff0000ff010100u64, 0xffff000000ffffffu64, 0xffff000000ff0000u64,
    0xffff000000ff0101u64, 0xffff00000000ffffu64, 0xffff00000000ff00u64, 0xffff0000000000ffu64,
    0xffff000000000000u64, 0xffff000000000001u64, 0xffff000000000100u64, 0xffff00000001ffffu64,
    0xffff00000001ff01u64, 0xffff000000010000u64, 0xffff0000000101ffu64, 0xffff000000010101u64,
    0xffff000001ffff00u64, 0xffff00000100ff00u64, 0xffff000001000000u64, 0xffff0000010001ffu64,
    0xffff000001000101u64, 0xffff00000101ff00u64, 0xffff0000010100ffu64, 0xffff000001010000u64,
    0xffff000001010001u64, 0xffff000001010100u64, 0xffff0001ff0000ffu64, 0xffff0001ff000100u64,
    0xffff000100ffff00u64, 0xffff000100ff00ffu64, 0xffff00010000ffffu64, 0xffff00010000ff01u64,
    0xffff000100000000u64, 0xffff0001000001ffu64, 0xffff00010001ffffu64, 0xffff00010001ff00u64,
    0xffff000100010001u64, 0xffff000100010100u64, 0xffff000101ff0000u64, 0xffff00010100ff00u64,
    0xffff0001010000ffu64, 0xffff000101000100u64, 0xffff01ffffffffffu64, 0xffff01ffffffff01u64,
    0xffff01ffffff01ffu64, 0xffff01ffffff0101u64, 0xffff01ffff000000u64, 0xffff01ffff01ffffu64,
    0xffff01ffff01ff01u64, 0xffff01ffff0101ffu64, 0xffff01ffff010101u64, 0xffff01ff00ff0000u64,
    0xffff01ff0000ff00u64, 0xffff01ff00000001u64, 0xffff01ff00010000u64, 0xffff01ff01ffffffu64,
    0xffff01ff01ffff01u64, 0xffff01ff01ff01ffu64, 0xffff01ff01ff0101u64, 0xffff01ff01000000u64,
    0xffff01ff0101ffffu64, 0xffff01ff0101ff01u64, 0xffff01ff010101ffu64, 0xffff01ff01010101u64,
    0xffff0100ffff0000u64, 0xffff0100ff00ff00u64, 0xffff0100ff0000ffu64, 0xffff0100ff000100u64,
    0xffff0100ff0100ffu64, 0xffff0100ff010000u64, 0xffff010000ffff00u64, 0xffff01000000ffffu64,
    0xffff01000000ff00u64, 0xffff010000000000u64, 0xffff01000001ff00u64, 0xffff0100000100ffu64,
    0xffff010000010100u64, 0xffff01000100ff00u64, 0xffff0100010000ffu64, 0xffff010001000001u64,
    0xffff010001000100u64, 0xffff010001010000u64, 0xffff0101ffffffffu64, 0xffff0101ffffff01u64,
    0xffff0101ffff01ffu64, 0xffff0101ffff0101u64, 0xffff0101ff000000u64, 0xffff0101ff01ffffu64,
    0xffff0101ff01ff01u64, 0xffff0101ff0101ffu64, 0xffff0101ff010101u64, 0xffff010100ff0000u64,
    0xffff01010000ff00u64, 0xffff010100000100u64, 0xffff01010001ff00u64, 0xffff010100010000u64,
    0xffff010101ffffffu64, 0xffff010101ffff01u64, 0xffff010101ff0000u64, 0xffff010101ff01ffu64,
    0xffff010101ff0101u64, 0xffff010101000000u64, 0xffff01010101ffffu64, 0xffff01010101ff01u64,
    0xffff0101010101ffu64, 0xffff010101010101u64, 0xff00ffffff00ffffu64, 0xff00ffffff00ff00u64,
    0xff00ffffff0000ffu64, 0xff00ffffff000100u64, 0xff00ffffff0100ffu64, 0xff00ffffff010000u64,
    0xff00ffff00ffff00u64, 0xff00ffff00ff00ffu64, 0xff00ffff0000ffffu64, 0xff00ffff00000000u64,
    0xff00ffff000001ffu64, 0xff00ffff0001ff00u64, 0xff00ffff000100ffu64, 0xff00ffff00010000u64,
    0xff00ffff00010100u64, 0xff00ffff0100ff00u64, 0xff00ffff010000ffu64, 0xff00ffff01000001u64,
    0xff00ffff0101ff00u64, 0xff00ffff01010000u64, 0xff00ff00ffffff00u64, 0xff00ff00ffff00ffu64,
    0xff00ff00ffff0001u64, 0xff00ff00ffff0100u64, 0xff00ff00ff00ffffu64, 0xff00ff00ff00ff01u64,
    0xff00ff00ff000000u64, 0xff00ff00ff0001ffu64, 0xff00ff00ff01ff00u64, 0xff00ff00ff0100ffu64,
    0xff00ff00ff010100u64, 0xff00ff0000ff0000u64, 0xff00ff0000ff0101u64, 0xff00ff000000ffffu64,
    0xff00ff000000ff00u64, 0xff00ff000000ff01u64, 0xff00ff00000000ffu64, 0xff00ff0000000000u64,
    0xff00ff0000000001u64, 0xff00ff0000000100u64, 0xff00ff000001ffffu64, 0xff00ff0000010000u64,
    0xff00ff0001ff00ffu64, 0xff00ff000100ff01u64, 0xff00ff0001000000u64, 0xff00ff000101ff00u64,
    0xff00ff00010100ffu64, 0xff00ff01ff00ff00u64, 0xff00ff01ff0000ffu64, 0xff00ff01ff000001u64,
    0xff00ff01ff010000u64, 0xff00ff0100ffffffu64, 0xff00ff0100ff0001u64, 0xff00ff0100ff0100u64,
    0xff00ff010000ff01u64, 0xff00ff0100000000u64, 0xff00ff01000001ffu64, 0xff00ff0100000101u64,
    0xff00ff01000100ffu64, 0xff00ff0100010001u64, 0xff00ff0101ff0000u64, 0xff00ff010100ff00u64,
    0xff00ff01010000ffu64, 0xff00ff0101000001u64, 0xff00ff0101010000u64, 0xff0000ffffffff00u64,
    0xff0000ffffff0001u64, 0xff0000ffffff0100u64, 0xff0000ffff0000ffu64, 0xff0000ffff000000u64,
    0xff0000ffff0001ffu64, 0xff0000ffff000100u64, 0xff0000ffff01ff00u64, 0xff0000ffff010001u64,
    0xff0000ff00ffff00u64, 0xff0000ff00ff0000u64, 0xff0000ff00ff0001u64, 0xff0000ff00ff01ffu64,
    0xff0000ff00ff0101u64, 0xff0000ff0000ff00u64, 0xff0000ff000000ffu64, 0xff0000ff00000000u64,
    0xff0000ff00000001u64, 0xff0000ff00000100u64, 0xff0000ff0001ff01u64, 0xff0000ff00010000u64,
    0xff0000ff000101ffu64, 0xff0000ff01ff00ffu64, 0xff0000ff01ff0100u64, 0xff0000ff0100ffffu64,
    0xff0000ff010000ffu64, 0xff0000ff01000000u64, 0xff0000ff010001ffu64, 0xff0000ff01000100u64,
    0xff0000ff01000101u64, 0xff0000ff0101ff00u64, 0xff0000ff010100ffu64, 0xff0000ff01010000u64,
    0xff0000ff01010100u64, 0xff000000ffffff01u64, 0xff000000ffff0000u64, 0xff000000ffff0101u64,
    0xff000000ff00ff00u64, 0xff000000ff0000ffu64, 0xff000000ff000000u64, 0xff000000ff000001u64,
    0xff000000ff000100u64, 0xff000000ff01ffffu64, 0xff000000ff01ff01u64, 0xff000000ff010000u64,
    0xff000000ff0101ffu64, 0xff000000ff010101u64, 0xff00000000ffff00u64, 0xff00000000ff00ffu64,
    0xff00000000ff0000u64, 0xff00000000ff0001u64, 0xff0000000000ff00u64, 0xff0000000000ff01u64,
    0xff000000000000ffu64, 0xff00000000000000u64, 0xff00000000000001u64, 0xff00000000000100u64,
    0xff00000000000101u64, 0xff0000000001ff00u64, 0xff000000000100ffu64, 0xff00000000010000u64,
    0xff00000000010001u64, 0xff00000000010100u64, 0xff00000001ffffffu64, 0xff00000001ffff01u64,
    0xff00000001ff00ffu64, 0xff00000001ff0000u64, 0xff00000001ff01ffu64, 0xff00000001ff0101u64,
    0xff0000000100ffffu64, 0xff0000000100ff00u64, 0xff000000010000ffu64, 0xff00000001000000u64,
    0xff00000001000001u64, 0xff00000001000100u64, 0xff00000001000101u64, 0xff0000000101ffffu64,
    0xff0000000101ff01u64, 0xff00000001010000u64, 0xff000001ffffff00u64, 0xff000001ffff00ffu64,
    0xff000001ffff0000u64, 0xff000001ffff0001u64, 0xff000001ff000000u64, 0xff000001ff000001u64,
    0xff000001ff0001ffu64, 0xff000001ff000101u64, 0xff000001ff01ff00u64, 0xff000001ff010001u64,
    0xff00000100ffffffu64, 0xff00000100ffff01u64, 0xff00000100ff00ffu64, 0xff00000100ff0000u64,
    0xff00000100ff01ffu64, 0xff00000100ff0101u64, 0xff0000010000ff00u64, 0xff00000100000000u64,
    0xff00000100000001u64, 0xff000001000001ffu64, 0xff00000100000100u64, 0xff0000010001ff00u64,
    0xff000001000100ffu64, 0xff00000100010000u64, 0xff000001000101ffu64, 0xff00000100010100u64,
    0xff00000100010101u64, 0xff00000101ff0001u64, 0xff00000101ff0101u64, 0xff0000010100ff01u64,
    0xff00000101000000u64, 0xff000001010100ffu64, 0xff00000101010100u64, 0xff0001ffff00ff00u64,
    0xff0001ffff000001u64, 0xff0001ffff010000u64, 0xff0001ff00ffff00u64, 0xff0001ff00ff00ffu64,
    0xff0001ff00ff0001u64, 0xff0001ff00ff0100u64, 0xff0001ff0000ffffu64, 0xff0001ff00000000u64,
    0xff0001ff000001ffu64, 0xff0001ff00000101u64, 0xff0001ff0001ffffu64, 0xff0001ff0001ff00u64,
    0xff0001ff000100ffu64, 0xff0001ff00010001u64, 0xff0001ff00010100u64, 0xff0001ff01ff0000u64,
    0xff0001ff0100ff00u64, 0xff0001ff010000ffu64, 0xff0001ff01010000u64, 0xff000100ff00ffffu64,
    0xff000100ff00ff01u64, 0xff000100ff000000u64, 0xff000100ff000101u64, 0xff000100ff01ff00u64,
    0xff000100ff010000u64, 0xff00010000ffff01u64, 0xff00010000ff00ffu64, 0xff00010000ff0000u64,
    0xff00010000ff01ffu64, 0xff0001000000ff00u64, 0xff000100000000ffu64, 0xff00010000000000u64,
    0xff00010000000001u64, 0xff00010000000100u64, 0xff00010000000101u64, 0xff0001000001ffffu64,
    0xff00010000010000u64, 0xff00010000010101u64, 0xff00010001ff0100u64, 0xff0001000100ff00u64,
    0xff0001000100ff01u64, 0xff00010001000000u64, 0xff000100010001ffu64, 0xff0001000101ff00u64,
    0xff00010001010001u64, 0xff00010001010100u64, 0xff000101ffff0100u64, 0xff000101ff000001u64,
    0xff000101ff0100ffu64, 0xff000101ff010001u64, 0xff00010100ff00ffu64, 0xff00010100ff0001u64,
    0xff00010100ff0100u64, 0xff0001010000ffffu64, 0xff0001010000ff01u64, 0xff00010100000000u64,
    0xff000101000001ffu64, 0xff0001010001ff00u64, 0xff00010100010001u64, 0xff00010100010100u64,
    0xff00010101ff0000u64, 0xff0001010100ff00u64, 0xff00010101000001u64, 0xff00010101000101u64,
    0xff01ffffffffffffu64, 0xff01ffffffffff01u64, 0xff01ffffffff01ffu64, 0xff01ffffffff0101u64,
    0xff01ffffff000000u64, 0xff01ffffff01ffffu64, 0xff01ffffff01ff01u64, 0xff01ffffff010000u64,
    0xff01ffffff0101ffu64, 0xff01ffffff010101u64, 0xff01ffff00ff0000u64, 0xff01ffff0000ff00u64,
    0xff01ffff00000100u64, 0xff01ffff0001ff00u64, 0xff01ffff00010000u64, 0xff01ffff01ffffffu64,
    0xff01ffff01ffff01u64, 0xff01ffff01ff01ffu64, 0xff01ffff01ff0101u64, 0xff01ffff01000000u64,
    0xff01ffff0101ffffu64, 0xff01ffff0101ff01u64, 0xff01ffff01010000u64, 0xff01ffff010101ffu64,
    0xff01ffff01010101u64, 0xff01ff00ffff0000u64, 0xff01ff00ff00ff00u64, 0xff01ff00ff0000ffu64,
    0xff01ff00ff000100u64, 0xff01ff00ff010000u64, 0xff01ff0000ffff01u64, 0xff01ff0000ff00ffu64,
    0xff01ff0000ff0100u64, 0xff01ff0000000000u64, 0xff01ff00000001ffu64, 0xff01ff0000000101u64,
    0xff01ff000001ff00u64, 0xff01ff00000100ffu64, 0xff01ff0000010000u64, 0xff01ff0000010001u64,
    0xff01ff0001ff0000u64, 0xff01ff000100ffffu64, 0xff01ff0001000001u64, 0xff01ff0001000100u64,
    0xff01ff0001010000u64, 0xff01ff01ffffff00u64, 0xff01ff01ffff01ffu64, 0xff01ff01ffff0101u64,
    0xff01ff01ff00ff00u64, 0xff01ff01ff000000u64, 0xff01ff01ff01ffffu64, 0xff01ff01ff01ff01u64,
    0xff01ff01ff0101ffu64, 0xff01ff01ff010101u64, 0xff01ff0100ff0000u64, 0xff01ff010000ff00u64,
    0xff01ff0100000001u64, 0xff01ff0100000100u64, 0xff01ff0100010000u64, 0xff01ff0101ffff00u64,
    0xff01ff0101ff01ffu64, 0xff01ff0101ff0101u64, 0xff01ff010100ff00u64, 0xff01ff0101000000u64,
    0xff01ff010101ffffu64, 0xff01ff010101ff01u64, 0xff01ff01010101ffu64, 0xff01ff0101010101u64,
    0xff0100ffffff0000u64, 0xff0100ffff0000ffu64, 0xff0100ffff000001u64, 0xff0100ffff000100u64,
    0xff0100ffff010000u64, 0xff0100ff00ff00ffu64, 0xff0100ff00ff0000u64, 0xff0100ff00ff0001u64,
    0xff0100ff00ff0100u64, 0xff0100ff0000ff01u64, 0xff0100ff00000000u64, 0xff0100ff000001ffu64,
    0xff0100ff00000101u64, 0xff0100ff00010001u64, 0xff0100ff01ff0000u64, 0xff0100ff0100ff00u64,
    0xff0100ff010000ffu64, 0xff0100ff01000100u64, 0xff0100ff0101ff00u64, 0xff0100ff01010000u64,
    0xff010000ffff0100u64, 0xff010000ff000000u64, 0xff010000ff01ff00u64, 0xff010000ff010100u64,
    0xff01000000ffffffu64, 0xff01000000ff0000u64, 0xff01000000ff01ffu64, 0xff0100000000ff00u64,
    0xff010000000000ffu64, 0xff01000000000000u64, 0xff01000000000100u64, 0xff0100000001ff01u64,
    0xff01000000010000u64, 0xff010000000101ffu64, 0xff01000001ff0100u64, 0xff0100000100ffffu64,
    0xff010000010000ffu64, 0xff01000001000000u64, 0xff010000010001ffu64, 0xff01000001000101u64,
    0xff0100000101ff00u64, 0xff010000010100ffu64, 0xff01000001010001u64, 0xff01000001010100u64,
    0xff010001ffff0000u64, 0xff010001ff00ffffu64, 0xff010001ff00ff01u64, 0xff010001ff000100u64,
    0xff010001ff010000u64, 0xff01000100ffff00u64, 0xff01000100ff0100u64, 0xff01000100000000u64,
    0xff0100010001ffffu64, 0xff0100010001ff00u64, 0xff01000100010100u64, 0xff01000101ff00ffu64,
    0xff01000101ff0001u64, 0xff0100010100ffffu64, 0xff01000101000101u64, 0xff0101ffffffffffu64,
    0xff0101ffffffff01u64, 0xff0101ffffff01ffu64, 0xff0101ffffff0101u64, 0xff0101ffff000000u64,
    0xff0101ffff01ffffu64, 0xff0101ffff01ff01u64, 0xff0101ffff0101ffu64, 0xff0101ffff010101u64,
    0xff0101ff00ff0000u64, 0xff0101ff0000ff00u64, 0xff0101ff000000ffu64, 0xff0101ff00010000u64,
    0xff0101ff01ffffffu64, 0xff0101ff01ffff01u64, 0xff0101ff01ff01ffu64, 0xff0101ff01ff0101u64,
    0xff0101ff0101ffffu64, 0xff0101ff0101ff01u64, 0xff0101ff010101ffu64, 0xff0101ff01010101u64,
    0xff010100ffff0100u64, 0xff010100ff00ff00u64, 0xff010100ff0000ffu64, 0xff010100ff000100u64,
    0xff010100ff010000u64, 0xff01010000ff0001u64, 0xff01010000ff0100u64, 0xff0101000000ff01u64,
    0xff01010000000000u64, 0xff0101000001ff00u64, 0xff010100000100ffu64, 0xff01010000010001u64,
    0xff01010000010100u64, 0xff01010001ff0000u64, 0xff0101000100ffffu64, 0xff01010001000001u64,
    0xff01010001000100u64, 0xff010100010100ffu64, 0xff01010001010000u64, 0xff010101ffffffffu64,
    0xff010101ffffff01u64, 0xff010101ffff01ffu64, 0xff010101ffff0101u64, 0xff010101ff01ffffu64,
    0xff010101ff01ff01u64, 0xff010101ff0101ffu64, 0xff010101ff010101u64, 0xff01010100ff0000u64,
    0xff0101010000ff00u64, 0xff01010100000001u64, 0xff01010100000100u64, 0xff01010100010000u64,
    0xff01010101ffffffu64, 0xff01010101ffff01u64, 0xff01010101ff01ffu64, 0xff01010101ff0101u64,
    0xff01010101000000u64, 0xff0101010101ffffu64, 0xff0101010101ff01u64, 0xff010101010101ffu64,
    0xff01010101010101u64, 0x00ffffffffff0000u64, 0x00ffffffff00ff00u64, 0x00ffffffff000001u64,
    0x00ffffffff010000u64, 0x00ffffff00ff0100u64, 0x00ffffff0000ff01u64, 0x00ffffff00000000u64,
    0x00ffffff000001ffu64, 0x00ffffff00000101u64, 0x00ffffff0001ff00u64, 0x00ffffff000100ffu64,
    0x00ffffff00010001u64, 0x00ffffff010000ffu64, 0x00ffffff01000100u64, 0x00ffffff0101ff00u64,
    0x00ffffff01010001u64, 0x00ffff00ffffffffu64, 0x00ffff00ffffff00u64, 0x00ffff00ffff00ffu64,
    0x00ffff00ffff0001u64, 0x00ffff00ffff0100u64, 0x00ffff00ff00ff01u64, 0x00ffff00ff000000u64,
    0x00ffff00ff000001u64, 0x00ffff00ff0001ffu64, 0x00ffff00ff000101u64, 0x00ffff00ff01ff00u64,
    0x00ffff00ff010001u64, 0x00ffff00ff010100u64, 0x00ffff0000ff0000u64, 0x00ffff0000ff01ffu64,
    0x00ffff0000ff0101u64, 0x00ffff000000ff00u64, 0x00ffff00000000ffu64, 0x00ffff0000000000u64,
    0x00ffff0000000001u64, 0x00ffff0000000100u64, 0x00ffff0000000101u64, 0x00ffff0000010000u64,
    0x00ffff00000101ffu64, 0x00ffff0000010101u64, 0x00ffff0001ffff00u64, 0x00ffff0001ff00ffu64,
    0x00ffff0001ff0001u64, 0x00ffff000100ffffu64, 0x00ffff000100ff01u64, 0x00ffff0001000000u64,
    0x00ffff000101ffffu64, 0x00ffff000101ff00u64, 0x00ffff000101ff01u64, 0x00ffff01ffff0000u64,
    0x00ffff01ff00ff00u64, 0x00ffff01ff0000ffu64, 0x00ffff01ff000001u64, 0x00ffff01ff010000u64,
    0x00ffff0100ffff00u64, 0x00ffff010000ff01u64, 0x00ffff0100000000u64, 0x00ffff0100000101u64,
    0x00ffff01000100ffu64, 0x00ffff0100010100u64, 0x00ffff0101ff0100u64, 0x00ffff01010000ffu64,
    0x00ffff0101010000u64, 0x00ff00ffffffff00u64, 0x00ff00ffff000000u64, 0x00ff00ffff000100u64,
    0x00ff00ffff010100u64, 0x00ff00ff00ff0000u64, 0x00ff00ff00ff01ffu64, 0x00ff00ff00ff0101u64,
    0x00ff00ff0000ff00u64, 0x00ff00ff000000ffu64, 0x00ff00ff00000000u64, 0x00ff00ff00000001u64,
    0x00ff00ff0001ff00u64, 0x00ff00ff0001ff01u64, 0x00ff00ff00010000u64, 0x00ff00ff000101ffu64,
    0x00ff00ff00010101u64, 0x00ff00ff01ffff00u64, 0x00ff00ff01ff0001u64, 0x00ff00ff01ff0100u64,
    0x00ff00ff0100ffffu64, 0x00ff00ff0100ff01u64, 0x00ff00ff01000000u64, 0x00ff00ff0101ffffu64,
    0x00ff00ff0101ff00u64, 0x00ff00ff01010100u64, 0x00ff0000ffffff00u64, 0x00ff0000ffffff01u64,
    0x00ff0000ffff0000u64, 0x00ff0000ffff0101u64, 0x00ff0000ff00ff00u64, 0x00ff0000ff0000ffu64,
    0x00ff0000ff000000u64, 0x00ff0000ff000001u64, 0x00ff0000ff000100u64, 0x00ff0000ff01ffffu64,
    0x00ff0000ff010000u64, 0x00ff0000ff010101u64, 0x00ff000000ffff00u64, 0x00ff000000ff00ffu64,
    0x00ff000000ff0000u64, 0x00ff000000ff0001u64, 0x00ff000000ff0100u64, 0x00ff00000000ffffu64,
    0x00ff00000000ff00u64, 0x00ff0000000000ffu64, 0x00ff000000000000u64, 0x00ff000000000001u64,
    0x00ff0000000001ffu64, 0x00ff000000000100u64, 0x00ff00000001ff00u64, 0x00ff0000000100ffu64,
    0x00ff000000010000u64, 0x00ff000000010001u64, 0x00ff000000010100u64, 0x00ff000001ffff01u64,
    0x00ff000001ff00ffu64, 0x00ff000001ff0000u64, 0x00ff000001ff01ffu64, 0x00ff00000100ff00u64,
    0x00ff0000010000ffu64, 0x00ff000001000000u64, 0x00ff000001000001u64, 0x00ff000001000100u64,
    0x00ff000001000101u64, 0x00ff000001010000u64, 0x00ff0000010101ffu64, 0x00ff000001010101u64,
    0x00ff0001ffffff00u64, 0x00ff0001ffff0000u64, 0x00ff0001ffff0100u64, 0x00ff0001ff0000ffu64,
    0x00ff0001ff000000u64, 0x00ff0001ff0001ffu64, 0x00ff0001ff000101u64, 0x00ff0001ff01ff00u64,
    0x00ff0001ff0100ffu64, 0x00ff0001ff010100u64, 0x00ff000100ffffffu64, 0x00ff000100ffff01u64,
    0x00ff000100ff0000u64, 0x00ff000100ff01ffu64, 0x00ff00010000ffffu64, 0x00ff00010000ff00u64,
    0x00ff00010000ff01u64, 0x00ff000100000000u64, 0x00ff000100000001u64, 0x00ff000100000100u64,
    0x00ff00010001ff01u64, 0x00ff000100010000u64, 0x00ff0001000101ffu64, 0x00ff000101ffff00u64,
    0x00ff000101ff0000u64, 0x00ff000101ff0101u64, 0x00ff0001010000ffu64, 0x00ff000101000000u64,
    0x00ff00010101ff00u64, 0x00ff0001010100ffu64, 0x00ff000101010001u64, 0x00ff01ffffff0000u64,
    0x00ff01ffff00ff00u64, 0x00ff01ffff000000u64, 0x00ff01ffff000101u64, 0x00ff01ffff010000u64,
    0x00ff01ff00ffff01u64, 0x00ff01ff00ff0100u64, 0x00ff01ff0000ffffu64, 0x00ff01ff00000000u64,
    0x00ff01ff000001ffu64, 0x00ff01ff0001ff00u64, 0x00ff01ff000100ffu64, 0x00ff01ff00010001u64,
    0x00ff01ff00010100u64, 0x00ff01ff01ff0000u64, 0x00ff01ff0100ff00u64, 0x00ff01ff010000ffu64,
    0x00ff01ff01000001u64, 0x00ff01ff01000100u64, 0x00ff01ff01010000u64, 0x00ff0100ffffff00u64,
    0x00ff0100ffff0000u64, 0x00ff0100ffff0001u64, 0x00ff0100ffff0101u64, 0x00ff0100ff00ffffu64,
    0x00ff0100ff0000ffu64, 0x00ff0100ff000000u64, 0x00ff0100ff0001ffu64, 0x00ff0100ff01ff00u64,
    0x00ff0100ff0100ffu64, 0x00ff0100ff010001u64, 0x00ff010000ffffffu64, 0x00ff010000ff0000u64,
    0x00ff010000ff0101u64, 0x00ff01000000ff00u64, 0x00ff01000000ff01u64, 0x00ff0100000000ffu64,
    0x00ff010000000000u64, 0x00ff010000000001u64, 0x00ff010000000100u64, 0x00ff01000001ffffu64,
    0x00ff01000001ff01u64, 0x00ff010000010000u64, 0x00ff010000010001u64, 0x00ff010000010101u64,
    0x00ff010001ff0001u64, 0x00ff010001ff0100u64, 0x00ff01000100ff01u64, 0x00ff010001000000u64,
    0x00ff010001000001u64, 0x00ff0100010001ffu64, 0x00ff01000101ff00u64, 0x00ff0100010100ffu64,
    0x00ff010001010001u64, 0x00ff010001010100u64, 0x00ff0101ff000001u64, 0x00ff010100ff00ffu64,
    0x00ff010100ff0001u64, 0x00ff010100ff0100u64, 0x00ff010100000000u64, 0x00ff0101000001ffu64,
    0x00ff010100000101u64, 0x00ff0101000100ffu64, 0x00ff010100010100u64, 0x00ff0101010000ffu64,
    0x00ff010101010000u64, 0x0000ffffffffff00u64, 0x0000ffffffff00ffu64, 0x0000ffffffff0000u64,
    0x0000ffffffff0001u64, 0x0000ffffffff0100u64, 0x0000ffffff00ff01u64, 0x0000ffffff000000u64,
    0x0000ffffff000101u64, 0x0000ffffff01ff00u64, 0x0000ffffff0100ffu64, 0x0000ffffff010100u64,
    0x0000ffff00ffffffu64, 0x0000ffff00ff0000u64, 0x0000ffff00ff01ffu64, 0x0000ffff0000ff00u64,
    0x0000ffff000000ffu64, 0x0000ffff00000000u64, 0x0000ffff00000001u64, 0x0000ffff00000100u64,
    0x0000ffff00010000u64, 0x0000ffff000101ffu64, 0x0000ffff01ff0001u64, 0x0000ffff01ff0100u64,
    0x0000ffff01000000u64, 0x0000ffff010001ffu64, 0x0000ffff0101ffffu64, 0x0000ffff0101ff00u64,
    0x0000ffff01010001u64, 0x0000ffff01010100u64, 0x0000ff00ffff0000u64, 0x0000ff00ffff01ffu64,
    0x0000ff00ffff0100u64, 0x0000ff00ffff0101u64, 0x0000ff00ff00ff00u64, 0x0000ff00ff0000ffu64,
    0x0000ff00ff000000u64, 0x0000ff00ff000001u64, 0x0000ff00ff0001ffu64, 0x0000ff00ff000100u64,
    0x0000ff00ff01ffffu64, 0x0000ff00ff010000u64, 0x0000ff00ff010001u64, 0x0000ff00ff0101ffu64,
    0x0000ff00ff010101u64, 0x0000ff0000ffff00u64, 0x0000ff0000ff00ffu64, 0x0000ff0000ff0000u64,
    0x0000ff0000ff0001u64, 0x0000ff0000ff0100u64, 0x0000ff000000ffffu64, 0x0000ff000000ff00u64,
    0x0000ff000000ff01u64, 0x0000ff00000000ffu64, 0x0000ff0000000000u64, 0x0000ff0000000001u64,
    0x0000ff00000001ffu64, 0x0000ff0000000100u64, 0x0000ff0000000101u64, 0x0000ff000001ff00u64,
    0x0000ff00000100ffu64, 0x0000ff0000010000u64, 0x0000ff0000010001u64, 0x0000ff0000010100u64,
    0x0000ff0001ffff01u64, 0x0000ff0001ff0000u64, 0x0000ff000100ff00u64, 0x0000ff00010000ffu64,
    0x0000ff0001000000u64, 0x0000ff0001000001u64, 0x0000ff0001000100u64, 0x0000ff000101ffffu64,
    0x0000ff0001010000u64, 0x0000ff0001010101u64, 0x0000ff01ffffff00u64, 0x0000ff01ffff0001u64,
    0x0000ff01ff00ff01u64, 0x0000ff01ff000000u64, 0x0000ff01ff000101u64, 0x0000ff01ff01ff00u64,
    0x0000ff01ff0100ffu64, 0x0000ff0100ffff01u64, 0x0000ff0100ff0000u64, 0x0000ff0100ff0101u64,
    0x0000ff010000ff00u64, 0x0000ff01000000ffu64, 0x0000ff0100000000u64, 0x0000ff0100000001u64,
    0x0000ff0100000100u64, 0x0000ff010001ff01u64, 0x0000ff0100010000u64, 0x0000ff0101ff0000u64,
    0x0000ff010100ffffu64, 0x0000ff010100ff01u64, 0x0000ff0101000000u64, 0x0000ff0101000100u64,
    0x0000ff0101000101u64, 0x0000ff01010100ffu64, 0x000000ffffff00ffu64, 0x000000ffffff0000u64,
    0x000000ffff00ff00u64, 0x000000ffff0000ffu64, 0x000000ffff000000u64, 0x000000ffff000001u64,
    0x000000ffff0001ffu64, 0x000000ffff000100u64, 0x000000ffff01ff00u64, 0x000000ffff010000u64,
    0x000000ffff0101ffu64, 0x000000ffff010101u64, 0x000000ff00ffff00u64, 0x000000ff00ff00ffu64,
    0x000000ff00ff0000u64, 0x000000ff00ff0001u64, 0x000000ff00ff0100u64, 0x000000ff00ff0101u64,
    0x000000ff0000ffffu64, 0x000000ff0000ff00u64, 0x000000ff000000ffu64, 0x000000ff00000000u64,
    0x000000ff00000001u64, 0x000000ff000001ffu64, 0x000000ff00000100u64, 0x000000ff00000101u64,
    0x000000ff0001ff00u64, 0x000000ff0001ff01u64, 0x000000ff000100ffu64, 0x000000ff00010000u64,
    0x000000ff00010001u64, 0x000000ff00010100u64, 0x000000ff01ffffffu64, 0x000000ff01ff01ffu64,
    0x000000ff01ff0101u64, 0x000000ff0100ff00u64, 0x000000ff010000ffu64, 0x000000ff01000000u64,
    0x000000ff01000001u64, 0x000000ff01000100u64, 0x000000ff0101ff00u64, 0x000000ff010100ffu64,
    0x000000ff01010000u64, 0x000000ff01010101u64, 0x00000000ffffff00u64, 0x00000000ffffff01u64,
    0x00000000ffff00ffu64, 0x00000000ffff0000u64, 0x00000000ffff0001u64, 0x00000000ffff0100u64,
    0x00000000ff00ffffu64, 0x00000000ff00ff00u64, 0x00000000ff00ff01u64, 0x00000000ff0000ffu64,
    0x00000000ff000000u64, 0x00000000ff000001u64, 0x00000000ff000100u64, 0x00000000ff000101u64,
    0x00000000ff01ff00u64, 0x00000000ff0100ffu64, 0x00000000ff010000u64, 0x00000000ff010001u64,
    0x00000000ff010100u64, 0x0000000000ffffffu64, 0x0000000000ffff00u64, 0x0000000000ffff01u64,
    0x0000000000ff00ffu64, 0x0000000000ff0000u64, 0x0000000000ff0001u64, 0x0000000000ff01ffu64,
    0x0000000000ff0100u64, 0x000000000000ffffu64, 0x000000000000ff00u64, 0x000000000000ff01u64,
    0x00000000000000ffu64, 0x0000000000000000u64, 0x0000000000000001u64, 0x00000000000001ffu64,
    0x0000000000000100u64, 0x0000000000000101u64, 0x000000000001ffffu64, 0x000000000001ff00u64,
    0x00000000000100ffu64, 0x0000000000010000u64, 0x0000000000010001u64, 0x00000000000101ffu64,
    0x0000000000010100u64, 0x0000000000010101u64, 0x0000000001ffff00u64, 0x0000000001ff00ffu64,
    0x0000000001ff0000u64, 0x0000000001ff0100u64, 0x0000000001ff0101u64, 0x000000000100ffffu64,
    0x000000000100ff00u64, 0x00000000010000ffu64, 0x0000000001000000u64, 0x0000000001000001u64,
    0x00000000010001ffu64, 0x0000000001000100u64, 0x000000000101ff00u64, 0x00000000010100ffu64,
    0x0000000001010000u64, 0x0000000001010001u64, 0x0000000001010100u64, 0x00000001ffffffffu64,
    0x00000001ffffff00u64, 0x00000001ffffff01u64, 0x00000001ffff00ffu64, 0x00000001ffff0001u64,
    0x00000001ffff01ffu64, 0x00000001ffff0100u64, 0x00000001ff00ff00u64, 0x00000001ff0000ffu64,
    0x00000001ff000000u64, 0x00000001ff0001ffu64, 0x00000001ff000100u64, 0x00000001ff01ffffu64,
    0x00000001ff01ff00u64, 0x00000001ff01ff01u64, 0x00000001ff0100ffu64, 0x00000001ff010000u64,
    0x00000001ff010001u64, 0x00000001ff0101ffu64, 0x00000001ff010100u64, 0x0000000100ffff00u64,
    0x0000000100ff0000u64, 0x0000000100ff0001u64, 0x0000000100ff01ffu64, 0x0000000100ff0100u64,
    0x0000000100ff0101u64, 0x000000010000ffffu64, 0x000000010000ff00u64, 0x000000010000ff01u64,
    0x00000001000000ffu64, 0x0000000100000000u64, 0x0000000100000001u64, 0x00000001000001ffu64,
    0x0000000100000100u64, 0x0000000100000101u64, 0x000000010001ff00u64, 0x00000001000100ffu64,
    0x0000000100010000u64, 0x0000000100010100u64, 0x0000000101ffff01u64, 0x0000000101ff0000u64,
    0x0000000101ff0001u64, 0x0000000101ff01ffu64, 0x0000000101ff0100u64, 0x0000000101ff0101u64,
    0x000000010100ff00u64, 0x0000000101000000u64, 0x0000000101000101u64, 0x000000010101ff01u64,
    0x0000000101010000u64, 0x0000000101010001u64, 0x00000001010101ffu64, 0x0000000101010100u64,
    0x000001ffffff00ffu64, 0x000001ffffff0000u64, 0x000001ffffff0001u64, 0x000001ffffff0100u64,
    0x000001ffff00ffffu64, 0x000001ffff000000u64, 0x000001ffff0001ffu64, 0x000001ffff01ff00u64,
    0x000001ffff010101u64, 0x000001ff00ff0000u64, 0x000001ff00ff01ffu64, 0x000001ff00ff0101u64,
    0x000001ff0000ff00u64, 0x000001ff000000ffu64, 0x000001ff00000000u64, 0x000001ff00000001u64,
    0x000001ff000001ffu64, 0x000001ff00000100u64, 0x000001ff0001ffffu64, 0x000001ff0001ff01u64,
    0x000001ff000100ffu64, 0x000001ff00010000u64, 0x000001ff01ffff01u64, 0x000001ff01ff0100u64,
    0x000001ff0100ffffu64, 0x000001ff0100ff01u64, 0x000001ff01000000u64, 0x000001ff010001ffu64,
    0x000001ff0101ff00u64, 0x000001ff01010100u64, 0x00000100ffffff00u64, 0x00000100ffffff01u64,
    0x00000100ffff0000u64, 0x00000100ffff0101u64, 0x00000100ff00ff00u64, 0x00000100ff0000ffu64,
    0x00000100ff000000u64, 0x00000100ff000001u64, 0x00000100ff000100u64, 0x00000100ff010000u64,
    0x0000010000ffff00u64, 0x0000010000ff00ffu64, 0x0000010000ff0000u64, 0x0000010000ff0001u64,
    0x0000010000ff0100u64, 0x000001000000ffffu64, 0x000001000000ff00u64, 0x000001000000ff01u64,
    0x00000100000000ffu64, 0x0000010000000000u64, 0x0000010000000001u64, 0x00000100000001ffu64,
    0x0000010000000100u64, 0x0000010000000101u64, 0x000001000001ff00u64, 0x00000100000100ffu64,
    0x0000010000010000u64, 0x0000010000010001u64, 0x0000010000010100u64, 0x0000010001ffff00u64,
    0x0000010001ff0000u64, 0x0000010001ff0100u64, 0x000001000100ff00u64, 0x00000100010000ffu64,
    0x0000010001000000u64, 0x0000010001000001u64, 0x00000100010001ffu64, 0x0000010001000100u64,
    0x0000010001010000u64, 0x00000101ffff00ffu64, 0x00000101ffff01ffu64, 0x00000101ff000000u64,
    0x00000101ff000101u64, 0x00000101ff01ffffu64, 0x00000101ff010000u64, 0x00000101ff010001u64,
    0x00000101ff010100u64, 0x0000010100ff0000u64, 0x0000010100ff01ffu64, 0x0000010100ff0100u64,
    0x000001010000ff00u64, 0x0000010100000000u64, 0x0000010100000001u64, 0x00000101000001ffu64,
    0x0000010100000100u64, 0x000001010001ff01u64, 0x0000010100010000u64, 0x00000101000101ffu64,
    0x0000010100010101u64, 0x0000010101ffff00u64, 0x0000010101ff0101u64, 0x000001010100ff01u64,
    0x0000010101000000u64, 0x0000010101000001u64, 0x00000101010001ffu64, 0x0000010101000101u64,
    0x000001010101ff00u64, 0x0001ffffffff0000u64, 0x0001ffffff0000ffu64, 0x0001ffffff000001u64,
    0x0001ffffff000100u64, 0x0001ffffff010000u64, 0x0001ffff00ff00ffu64, 0x0001ffff0000ffffu64,
    0x0001ffff00000000u64, 0x0001ffff00000001u64, 0x0001ffff000001ffu64, 0x0001ffff00000101u64,
    0x0001ffff0001ff00u64, 0x0001ffff000100ffu64, 0x0001ffff00010001u64, 0x0001ffff00010100u64,
    0x0001ffff01ffff00u64, 0x0001ffff01000001u64, 0x0001ffff01010000u64, 0x0001ff00ffffff00u64,
    0x0001ff00ffff00ffu64, 0x0001ff00ffff0001u64, 0x0001ff00ffff0100u64, 0x0001ff00ff00ff01u64,
    0x0001ff00ff000000u64, 0x0001ff00ff01ff00u64, 0x0001ff00ff01ff01u64, 0x0001ff00ff010001u64,
    0x0001ff00ff010100u64, 0x0001ff0000ff0000u64, 0x0001ff0000ff0100u64, 0x0001ff000000ff00u64,
    0x0001ff0000000000u64, 0x0001ff0000000001u64, 0x0001ff0000000100u64, 0x0001ff0000010000u64,
    0x0001ff0000010001u64, 0x0001ff0000010101u64, 0x0001ff0001ff00ffu64, 0x0001ff0001ff0101u64,
    0x0001ff000100ff01u64, 0x0001ff0001000000u64, 0x0001ff000101ff00u64, 0x0001ff0001010001u64,
    0x0001ff0001010100u64, 0x0001ff01ff00ff00u64, 0x0001ff01ff000001u64, 0x0001ff01ff000100u64,
    0x0001ff0100ffffffu64, 0x0001ff0100ffff00u64, 0x0001ff0100ff0001u64, 0x0001ff0100000000u64,
    0x0001ff0100000001u64, 0x0001ff01000001ffu64, 0x0001ff010001ffffu64, 0x0001ff0101ff0000u64,
    0x0001ff010100ff00u64, 0x0001ff0101000001u64, 0x0001ff0101010000u64, 0x000100ffff00ff00u64,
    0x000100ffff00ff01u64, 0x000100ffff000000u64, 0x000100ffff000001u64, 0x000100ffff000101u64,
    0x000100ffff01ff00u64, 0x000100ffff010001u64, 0x000100ffff010100u64, 0x000100ff00ffffffu64,
    0x000100ff00ffff01u64, 0x000100ff00ff0000u64, 0x000100ff00ff01ffu64, 0x000100ff00ff0101u64,
    0x000100ff0000ff00u64, 0x000100ff000000ffu64, 0x000100ff00000000u64, 0x000100ff00000001u64,
    0x000100ff00000100u64, 0x000100ff00000101u64, 0x000100ff0001ffffu64, 0x000100ff0001ff01u64,
    0x000100ff00010000u64, 0x000100ff01ff00ffu64, 0x000100ff01ff0000u64, 0x000100ff01ff0100u64,
    0x000100ff0100ffffu64, 0x000100ff0100ff01u64, 0x000100ff010000ffu64, 0x000100ff01000000u64,
    0x000100ff01000001u64, 0x000100ff010001ffu64, 0x000100ff01000101u64, 0x000100ff0101ff00u64,
    0x000100ff010100ffu64, 0x000100ff01010100u64, 0x00010000ffff0000u64, 0x00010000ffff01ffu64,
    0x00010000ffff0101u64, 0x00010000ff00ff00u64, 0x00010000ff000000u64, 0x00010000ff000001u64,
    0x00010000ff000100u64, 0x0001000000ff00ffu64, 0x0001000000ff0000u64, 0x0001000000ff0001u64,
    0x0001000000ff0100u64, 0x000100000000ffffu64, 0x000100000000ff00u64, 0x00010000000000ffu64,
    0x0001000000000000u64, 0x0001000000000001u64, 0x0001000000000100u64, 0x000100000001ff00u64,
    0x00010000000100ffu64, 0x0001000000010000u64, 0x0001000000010001u64, 0x0001000000010100u64,
    0x0001000001ff0001u64, 0x0001000001ff0100u64, 0x0001000001ff0101u64, 0x000100000100ff00u64,
    0x0001000001000000u64, 0x0001000001000001u64, 0x0001000001000100u64, 0x0001000001000101u64,
    0x000100000101ff01u64, 0x0001000001010000u64, 0x0001000001010001u64, 0x00010000010101ffu64,
    0x00010001ffffff01u64, 0x00010001ffff0100u64, 0x00010001ff000000u64, 0x00010001ff01ffffu64,
    0x00010001ff010001u64, 0x00010001ff0101ffu64, 0x00010001ff010100u64, 0x0001000100ffffffu64,
    0x0001000100ff0000u64, 0x0001000100ff01ffu64, 0x0001000100ff0101u64, 0x000100010000ff00u64,
    0x00010001000000ffu64, 0x0001000100000000u64, 0x0001000100000001u64, 0x00010001000001ffu64,
    0x0001000100000101u64, 0x000100010001ffffu64, 0x0001000100010000u64, 0x00010001000101ffu64,
    0x0001000101ffffffu64, 0x0001000101ffff01u64, 0x0001000101ff0000u64, 0x0001000101ff0101u64,
    0x00010001010000ffu64, 0x0001000101000001u64, 0x00010001010001ffu64, 0x0001000101000100u64,
    0x000100010101ffffu64, 0x00010001010100ffu64, 0x0001000101010001u64, 0x0001000101010101u64,
    0x000101ffff000001u64, 0x000101ffff000100u64, 0x000101ffff010000u64, 0x000101ff00ffff00u64,
    0x000101ff0000ff01u64, 0x000101ff00000000u64, 0x000101ff00000101u64, 0x000101ff0001ff00u64,
    0x000101ff00010100u64, 0x000101ff01ff0000u64, 0x000101ff0100ff00u64, 0x000101ff010001ffu64,
    0x000101ff01010001u64, 0x00010100ffffff00u64, 0x00010100ffff00ffu64, 0x00010100ff00ffffu64,
    0x00010100ff000000u64, 0x00010100ff01ff00u64, 0x00010100ff0100ffu64, 0x00010100ff010001u64,
    0x00010100ff010100u64, 0x0001010000ffffffu64, 0x0001010000ffff00u64, 0x0001010000ff0000u64,
    0x0001010000ff0001u64, 0x0001010000ff01ffu64, 0x000101000000ff00u64, 0x00010100000000ffu64,
    0x0001010000000000u64, 0x0001010000000001u64, 0x0001010000000100u64, 0x000101000001ffffu64,
    0x0001010000010000u64, 0x0001010000010101u64, 0x0001010001ffff01u64, 0x0001010001ff00ffu64,
    0x0001010001ff0101u64, 0x0001010001000000u64, 0x000101000101ff00u64, 0x00010100010100ffu64,
    0x0001010001010000u64, 0x0001010001010100u64, 0x00010101ff00ff00u64, 0x00010101ff000001u64,
    0x00010101ff0001ffu64, 0x0001010100ffff00u64, 0x0001010100ff00ffu64, 0x0001010100ff0100u64,
    0x000101010000ffffu64, 0x0001010100000000u64, 0x00010101000001ffu64, 0x0001010100000101u64,
    0x00010101000100ffu64, 0x0001010100010000u64, 0x0001010100010100u64, 0x0001010101ff0001u64,
    0x00010101010000ffu64, 0x00010101010001ffu64, 0x0001010101000101u64, 0x0001010101010001u64,
    0x01ffffffffffffffu64, 0x01ffffffffffff01u64, 0x01ffffffffff01ffu64, 0x01ffffffffff0101u64,
    0x01ffffffff01ffffu64, 0x01ffffffff01ff01u64, 0x01ffffffff0101ffu64, 0x01ffffffff010101u64,
    0x01ffffff00ff0000u64, 0x01ffffff0000ffffu64, 0x01ffffff0000ff00u64, 0x01ffffff000000ffu64,
    0x01ffffff00000001u64, 0x01ffffff00000100u64, 0x01ffffff00010000u64, 0x01ffffff01ffffffu64,
    0x01ffffff01ffff01u64, 0x01ffffff01ff01ffu64, 0x01ffffff01ff0101u64, 0x01ffffff01000000u64,
    0x01ffffff0101ffffu64, 0x01ffffff0101ff01u64, 0x01ffffff010101ffu64, 0x01ffffff01010101u64,
    0x01ffff00ffff0000u64, 0x01ffff00ff00ff00u64, 0x01ffff00ff0000ffu64, 0x01ffff00ff000001u64,
    0x01ffff00ff000100u64, 0x01ffff00ff010000u64, 0x01ffff0000ffff00u64, 0x01ffff0000ff00ffu64,
    0x01ffff0000ff0100u64, 0x01ffff000000ffffu64, 0x01ffff000000ff01u64, 0x01ffff0000000000u64,
    0x01ffff0000000001u64, 0x01ffff00000001ffu64, 0x01ffff0000000100u64, 0x01ffff00000100ffu64,
    0x01ffff0000010001u64, 0x01ffff0000010100u64, 0x01ffff0001ff0000u64, 0x01ffff0001ff0100u64,
    0x01ffff00010000ffu64, 0x01ffff0001000001u64, 0x01ffff0001000100u64, 0x01ffff0001010000u64,
    0x01ffff01ffffffffu64, 0x01ffff01ffffff01u64, 0x01ffff01ffff01ffu64, 0x01ffff01ffff0101u64,
    0x01ffff01ff000000u64, 0x01ffff01ff01ffffu64, 0x01ffff01ff01ff01u64, 0x01ffff01ff0101ffu64,
    0x01ffff01ff010101u64, 0x01ffff010000ff00u64, 0x01ffff01000000ffu64, 0x01ffff0100000100u64,
    0x01ffff0100010000u64, 0x01ffff0101ffffffu64, 0x01ffff0101ffff01u64, 0x01ffff0101ff01ffu64,
    0x01ffff0101ff0101u64, 0x01ffff0101000000u64, 0x01ffff010101ffffu64, 0x01ffff010101ff01u64,
    0x01ffff01010101ffu64, 0x01ffff0101010101u64, 0x01ff00ffff0000ffu64, 0x01ff00ffff000100u64,
    0x01ff00ff00ffff00u64, 0x01ff00ff00ff00ffu64, 0x01ff00ff0000ff00u64, 0x01ff00ff00000000u64,
    0x01ff00ff00000101u64, 0x01ff00ff0001ff00u64, 0x01ff00ff000100ffu64, 0x01ff00ff00010100u64,
    0x01ff00ff010000ffu64, 0x01ff00ff01000100u64, 0x01ff0000ffffff00u64, 0x01ff0000ffff0100u64,
    0x01ff0000ff00ff01u64, 0x01ff0000ff000000u64, 0x01ff0000ff000101u64, 0x01ff0000ff010001u64,
    0x01ff0000ff010100u64, 0x01ff000000ffffffu64, 0x01ff000000ffff00u64, 0x01ff000000ff0000u64,
    0x01ff000000ff01ffu64, 0x01ff00000000ff00u64, 0x01ff0000000000ffu64, 0x01ff000000000000u64,
    0x01ff000000000001u64, 0x01ff000000000100u64, 0x01ff000000000101u64, 0x01ff000000010000u64,
    0x01ff000000010001u64, 0x01ff0000000101ffu64, 0x01ff000000010101u64, 0x01ff000001ffff00u64,
    0x01ff000001ff00ffu64, 0x01ff000001ff0001u64, 0x01ff000001ff0100u64, 0x01ff00000100ffffu64,
    0x01ff00000100ff01u64, 0x01ff000001000000u64, 0x01ff0000010001ffu64, 0x01ff000001010001u64,
    0x01ff0001ff00ff00u64, 0x01ff0001ff000001u64, 0x01ff0001ff000100u64, 0x01ff0001ff010000u64,
    0x01ff000100ffff00u64, 0x01ff000100ff00ffu64, 0x01ff000100ff0100u64, 0x01ff000100ff0101u64,
    0x01ff00010000ffffu64, 0x01ff000100000000u64, 0x01ff000100000100u64, 0x01ff000100000101u64,
    0x01ff00010001ff00u64, 0x01ff000100010001u64, 0x01ff000100010101u64, 0x01ff000101ff0000u64,
    0x01ff00010100ff00u64, 0x01ff000101000101u64, 0x01ff0001010100ffu64, 0x01ff01ffffffffffu64,
    0x01ff01ffffffff01u64, 0x01ff01ffffff01ffu64, 0x01ff01ffffff0101u64, 0x01ff01ffff000000u64,
    0x01ff01ffff01ffffu64, 0x01ff01ffff01ff01u64, 0x01ff01ffff0101ffu64, 0x01ff01ffff010101u64,
    0x01ff01ff00ffff00u64, 0x01ff01ff00ff0000u64, 0x01ff01ff0000ff00u64, 0x01ff01ff000000ffu64,
    0x01ff01ff00000100u64, 0x01ff01ff00010000u64, 0x01ff01ff00010100u64, 0x01ff01ff01ffffffu64,
    0x01ff01ff01ffff01u64, 0x01ff01ff01ff01ffu64, 0x01ff01ff01ff0101u64, 0x01ff01ff01000000u64,
    0x01ff01ff0101ffffu64, 0x01ff01ff0101ff01u64, 0x01ff01ff010101ffu64, 0x01ff01ff01010101u64,
    0x01ff0100ffff0000u64, 0x01ff0100ffff0001u64, 0x01ff0100ff00ff00u64, 0x01ff0100ff0000ffu64,
    0x01ff0100ff000001u64, 0x01ff0100ff010000u64, 0x01ff010000ffff00u64, 0x01ff010000ff00ffu64,
    0x01ff010000ff0001u64, 0x01ff010000ff0100u64, 0x01ff01000000ffffu64, 0x01ff01000000ff01u64,
    0x01ff010000000000u64, 0x01ff010000000101u64, 0x01ff01000001ff00u64, 0x01ff0100000100ffu64,
    0x01ff010001ff0000u64, 0x01ff010001000001u64, 0x01ff010001000100u64, 0x01ff010001010000u64,
    0x01ff0101ffffffffu64, 0x01ff0101ffffff01u64, 0x01ff0101ffff01ffu64, 0x01ff0101ffff0101u64,
    0x01ff0101ff000000u64, 0x01ff0101ff01ffffu64, 0x01ff0101ff01ff01u64, 0x01ff0101ff0101ffu64,
    0x01ff0101ff010101u64, 0x01ff010100ff0000u64, 0x01ff01010000ff00u64, 0x01ff0101000000ffu64,
    0x01ff010100000001u64, 0x01ff010101ffffffu64, 0x01ff010101ffff01u64, 0x01ff010101ff01ffu64,
    0x01ff010101ff0101u64, 0x01ff010101000000u64, 0x01ff01010101ffffu64, 0x01ff01010101ff01u64,
    0x01ff0101010101ffu64, 0x01ff010101010101u64, 0x0100ffffffff0000u64, 0x0100ffffff00ff00u64,
    0x0100ffffff000001u64, 0x0100ffffff0001ffu64, 0x0100ffffff000100u64, 0x0100ffffff010000u64,
    0x0100ffff00ffff00u64, 0x0100ffff00ff0001u64, 0x0100ffff00ff0100u64, 0x0100ffff00000000u64,
    0x0100ffff000001ffu64, 0x0100ffff00000101u64, 0x0100ffff00010100u64, 0x0100ffff00010101u64,
    0x0100ffff01ff0000u64, 0x0100ffff0100ff00u64, 0x0100ffff010000ffu64, 0x0100ffff01000001u64,
    0x0100ffff01000100u64, 0x0100ffff01010000u64, 0x0100ff00ffffff00u64, 0x0100ff00ffff00ffu64,
    0x0100ff00ffff0001u64, 0x0100ff00ffff0100u64, 0x0100ff00ff00ffffu64, 0x0100ff00ff000000u64,
    0x0100ff00ff0001ffu64, 0x0100ff00ff000101u64, 0x0100ff00ff01ff00u64, 0x0100ff00ff0100ffu64,
    0x0100ff00ff010001u64, 0x0100ff00ff010100u64, 0x0100ff0000ffffffu64, 0x0100ff0000ff0000u64,
    0x0100ff000000ffffu64, 0x0100ff000000ff00u64, 0x0100ff00000000ffu64, 0x0100ff0000000000u64,
    0x0100ff0000000001u64, 0x0100ff0000000100u64, 0x0100ff000001ff01u64, 0x0100ff0000010000u64,
    0x0100ff0001ff00ffu64, 0x0100ff0001ff0001u64, 0x0100ff000100ff01u64, 0x0100ff0001000000u64,
    0x0100ff00010001ffu64, 0x0100ff000101ff00u64, 0x0100ff00010100ffu64, 0x0100ff0001010001u64,
    0x0100ff0001010100u64, 0x0100ff01ffff0000u64, 0x0100ff01ff00ff00u64, 0x0100ff01ff0000ffu64,
    0x0100ff01ff000100u64, 0x0100ff01ff010000u64, 0x0100ff0100ff00ffu64, 0x0100ff0100ff0001u64,
    0x0100ff0100ff0100u64, 0x0100ff010000ffffu64, 0x0100ff010000ff01u64, 0x0100ff0100000000u64,
    0x0100ff01000001ffu64, 0x0100ff0100010001u64, 0x0100ff0100010100u64, 0x0100ff0101ff0000u64,
    0x0100ff01010000ffu64, 0x0100ff0101000001u64, 0x0100ff0101010100u64, 0x010000ffffffff00u64,
    0x010000ffffff00ffu64, 0x010000ffffff0001u64, 0x010000ffff00ffffu64, 0x010000ffff000000u64,
    0x010000ffff0001ffu64, 0x010000ffff010001u64, 0x010000ff00ffffffu64, 0x010000ff00ff0101u64,
    0x010000ff0000ff00u64, 0x010000ff000000ffu64, 0x010000ff00000000u64, 0x010000ff00000001u64,
    0x010000ff000001ffu64, 0x010000ff00000100u64, 0x010000ff0001ffffu64, 0x010000ff0001ff00u64,
    0x010000ff0001ff01u64, 0x010000ff00010000u64, 0x010000ff01ff00ffu64, 0x010000ff01ff0001u64,
    0x010000ff0100ff01u64, 0x010000ff010000ffu64, 0x010000ff01000000u64, 0x010000ff010001ffu64,
    0x010000ff0101ff00u64, 0x010000ff01010100u64, 0x01000000ffffffffu64, 0x01000000ffff0000u64,
    0x01000000ffff01ffu64, 0x01000000ffff0101u64, 0x01000000ff00ffffu64, 0x01000000ff00ff00u64,
    0x01000000ff0000ffu64, 0x01000000ff000000u64, 0x01000000ff000001u64, 0x01000000ff000100u64,
    0x01000000ff01ff00u64, 0x01000000ff010000u64, 0x01000000ff010100u64, 0x01000000ff010101u64,
    0x0100000000ffff00u64, 0x0100000000ff00ffu64, 0x0100000000ff0000u64, 0x0100000000ff0001u64,
    0x0100000000ff0100u64, 0x010000000000ffffu64, 0x010000000000ff00u64, 0x010000000000ff01u64,
    0x01000000000000ffu64, 0x0100000000000000u64, 0x0100000000000001u64, 0x01000000000001ffu64,
    0x0100000000000100u64, 0x0100000000000101u64, 0x010000000001ff00u64, 0x01000000000100ffu64,
    0x0100000000010000u64, 0x0100000000010001u64, 0x0100000000010100u64, 0x0100000001ffff00u64,
    0x0100000001ff0000u64, 0x0100000001ff01ffu64, 0x010000000100ff00u64, 0x010000000100ff01u64,
    0x01000000010000ffu64, 0x0100000001000000u64, 0x0100000001000001u64, 0x0100000001000100u64,
    0x0100000001000101u64, 0x010000000101ffffu64, 0x010000000101ff01u64, 0x0100000001010000u64,
    0x01000000010101ffu64, 0x0100000001010101u64, 0x01000001ffffff00u64, 0x01000001ffff00ffu64,
    0x01000001ff00ffffu64, 0x01000001ff000000u64, 0x01000001ff000100u64, 0x01000001ff01ffffu64,
    0x01000001ff010001u64, 0x01000001ff010100u64, 0x0100000100ff0000u64, 0x0100000100ff01ffu64,
    0x0100000100ff0100u64, 0x010000010000ff00u64, 0x010000010000ff01u64, 0x0100000100000000u64,
    0x0100000100000001u64, 0x0100000100000100u64, 0x0100000100010000u64, 0x01000001000101ffu64,
    0x0100000101ffff01u64, 0x0100000101ff00ffu64, 0x0100000101ff0100u64, 0x0100000101ff0101u64,
    0x010000010100ff01u64, 0x01000001010000ffu64, 0x0100000101000000u64, 0x01000001010100ffu64,
    0x0100000101010001u64, 0x0100000101010100u64, 0x010001ffffff0000u64, 0x010001ffff000001u64,
    0x010001ffff000100u64, 0x010001ffff010000u64, 0x010001ff00ffff00u64, 0x010001ff00ff0001u64,
    0x010001ff0000ffffu64, 0x010001ff0000ff01u64, 0x010001ff00000000u64, 0x010001ff00000001u64,
    0x010001ff00000101u64, 0x010001ff000100ffu64, 0x010001ff00010000u64, 0x010001ff01ff0000u64,
    0x010001ff0100ff00u64, 0x010001ff01000001u64, 0x010001ff01000100u64, 0x010001ff01010000u64,
    0x01000100ffff00ffu64, 0x01000100ffff0001u64, 0x01000100ffff0100u64, 0x01000100ff00ffffu64,
    0x01000100ff00ff01u64, 0x01000100ff000000u64, 0x01000100ff0001ffu64, 0x01000100ff000101u64,
    0x01000100ff01ffffu64, 0x01000100ff01ff00u64, 0x01000100ff0100ffu64, 0x01000100ff010001u64,
    0x0100010000ffffffu64, 0x0100010000ffff01u64, 0x0100010000ff0000u64, 0x0100010000ff01ffu64,
    0x0100010000ff0101u64, 0x010001000000ff00u64, 0x01000100000000ffu64, 0x0100010000000000u64,
    0x0100010000000001u64, 0x0100010000000100u64, 0x010001000001ff01u64, 0x0100010000010000u64,
    0x0100010000010001u64, 0x0100010000010101u64, 0x0100010001ffff00u64, 0x0100010001ff00ffu64,
    0x010001000100ffffu64, 0x010001000100ff01u64, 0x0100010001000000u64, 0x0100010001000101u64,
    0x010001000101ff00u64, 0x0100010001010001u64, 0x01000101ffff0000u64, 0x01000101ff000000u64,
    0x01000101ff010000u64, 0x0100010100ff00ffu64, 0x0100010100ff0001u64, 0x0100010100ff0100u64,
    0x010001010000ffffu64, 0x0100010100000000u64, 0x01000101000001ffu64, 0x010001010001ff00u64,
    0x0100010101ff0000u64, 0x010001010100ff00u64, 0x01000101010000ffu64, 0x0100010101000000u64,
    0x0100010101000001u64, 0x0101ffffffffffffu64, 0x0101ffffffffff01u64, 0x0101ffffffff01ffu64,
    0x0101ffffffff0101u64, 0x0101ffffff000000u64, 0x0101ffffff01ffffu64, 0x0101ffffff01ff01u64,
    0x0101ffffff0101ffu64, 0x0101ffffff010101u64, 0x0101ffff00ff0000u64, 0x0101ffff0000ff00u64,
    0x0101ffff000000ffu64, 0x0101ffff00000001u64, 0x0101ffff00000100u64, 0x0101ffff01ffffffu64,
    0x0101ffff01ffff01u64, 0x0101ffff01ff01ffu64, 0x0101ffff01ff0101u64, 0x0101ffff01000000u64,
    0x0101ffff0101ffffu64, 0x0101ffff0101ff01u64, 0x0101ffff010101ffu64, 0x0101ffff01010101u64,
    0x0101ff00ffff0000u64, 0x0101ff00ffff0100u64, 0x0101ff00ff00ff00u64, 0x0101ff00ff0000ffu64,
    0x0101ff00ff000001u64, 0x0101ff00ff000100u64, 0x0101ff00ff000101u64, 0x0101ff0000ff0001u64,
    0x0101ff0000ff0100u64, 0x0101ff000000ff00u64, 0x0101ff0000000000u64, 0x0101ff00000001ffu64,
    0x0101ff0000000101u64, 0x0101ff000001ff00u64, 0x0101ff00000100ffu64, 0x0101ff0001ff0000u64,
    0x0101ff000100ffffu64, 0x0101ff000100ff01u64, 0x0101ff0001000001u64, 0x0101ff0001000100u64,
    0x0101ff01ffffff01u64, 0x0101ff01ffff01ffu64, 0x0101ff01ffff0101u64, 0x0101ff01ff00ffffu64,
    0x0101ff01ff000100u64, 0x0101ff01ff01ff01u64, 0x0101ff01ff0101ffu64, 0x0101ff01ff010101u64,
    0x0101ff0100ff0000u64, 0x0101ff010000ff00u64, 0x0101ff0100000001u64, 0x0101ff0100000100u64,
    0x0101ff0100010000u64, 0x0101ff0101ffffffu64, 0x0101ff0101ffff01u64, 0x0101ff0101ff01ffu64,
    0x0101ff0101ff0101u64, 0x0101ff0101000000u64, 0x0101ff010101ffffu64, 0x0101ff010101ff01u64,
    0x0101ff01010101ffu64, 0x0101ff0101010101u64, 0x010100ffff000100u64, 0x010100ffff010000u64,
    0x010100ff00ffff00u64, 0x010100ff00ff00ffu64, 0x010100ff0000ffffu64, 0x010100ff000000ffu64,
    0x010100ff00000000u64, 0x010100ff000001ffu64, 0x010100ff00000101u64, 0x010100ff0001ff00u64,
    0x010100ff00010000u64, 0x010100ff00010001u64, 0x010100ff000101ffu64, 0x010100ff00010100u64,
    0x010100ff01ff0000u64, 0x01010000ffff0001u64, 0x01010000ffff0100u64, 0x01010000ff00ffffu64,
    0x01010000ff00ff01u64, 0x01010000ff000000u64, 0x01010000ff0001ffu64, 0x01010000ff010001u64,
    0x01010000ff010100u64, 0x0101000000ffff01u64, 0x0101000000ff0000u64, 0x010100000000ff00u64,
    0x01010000000000ffu64, 0x0101000000000000u64, 0x0101000000000001u64, 0x0101000000000100u64,
    0x0101000000010000u64, 0x0101000000010101u64, 0x0101000001ffff00u64, 0x0101000001ff00ffu64,
    0x0101000001ff0000u64, 0x0101000001ff0001u64, 0x0101000001ff0100u64, 0x010100000100ff01u64,
    0x0101000001000000u64, 0x01010000010001ffu64, 0x01010001ffff0000u64, 0x01010001ff00ff00u64,
    0x01010001ff000001u64, 0x01010001ff000101u64, 0x01010001ff01ff00u64, 0x01010001ff010000u64,
    0x0101000100ff00ffu64, 0x0101000100ff0001u64, 0x0101000100ff0101u64, 0x010100010000ff01u64,
    0x0101000100000000u64, 0x0101000100000001u64, 0x01010001000001ffu64, 0x010100010001ffffu64,
    0x010100010001ff01u64, 0x0101000101ff0001u64, 0x010100010100ffffu64, 0x0101000101000000u64,
    0x0101000101000001u64, 0x0101000101000100u64, 0x010100010101ff00u64, 0x01010001010100ffu64,
    0x0101000101010001u64, 0x010101ffffffffffu64, 0x010101ffffffff01u64, 0x010101ffffff01ffu64,
    0x010101ffffff0101u64, 0x010101ffff01ffffu64, 0x010101ffff01ff01u64, 0x010101ffff0101ffu64,
    0x010101ffff010101u64, 0x010101ff0000ff00u64, 0x010101ff000000ffu64, 0x010101ff00000001u64,
    0x010101ff00000100u64, 0x010101ff01ffffffu64, 0x010101ff01ffff01u64, 0x010101ff01ff01ffu64,
    0x010101ff01ff0101u64, 0x010101ff01000000u64, 0x010101ff0101ffffu64, 0x010101ff0101ff01u64,
    0x010101ff010101ffu64, 0x010101ff01010101u64, 0x01010100ffff0000u64, 0x01010100ff0000ffu64,
    0x01010100ff000100u64, 0x01010100ff01ff00u64, 0x01010100ff010000u64, 0x0101010000ffff00u64,
    0x010101000000ffffu64, 0x0101010000000000u64, 0x0101010000000101u64, 0x010101000001ff00u64,
    0x0101010000010001u64, 0x0101010000010100u64, 0x010101000100ffffu64, 0x0101010001000001u64,
    0x01010101ffffffffu64, 0x01010101ffffff01u64, 0x01010101ffff01ffu64, 0x01010101ffff0101u64,
    0x01010101ff01ffffu64, 0x01010101ff01ff01u64, 0x01010101ff0101ffu64, 0x01010101ff010101u64,
    0x010101010000ff00u64, 0x01010101000000ffu64, 0x0101010100000001u64, 0x0101010101ffffffu64,
    0x0101010101ffff01u64, 0x0101010101ff01ffu64, 0x0101010101ff0101u64, 0x0101010101000000u64,
    0x010101010101ffffu64, 0x010101010101ff01u64, 0x01010101010101ffu64, 0x0101010101010101u64,
];

fn require_len(raw: &[u8], needed: usize) -> Result<(), GgufError> {
    if raw.len() < needed {
        return Err(GgufError::TruncatedTensorData {
            needed,
            got: raw.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_roundtrip() {
        let values = [1.0f32, -2.5, 0.0, 3.25];
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let decoded = dequantize(GgmlType::F32, &raw, 4).unwrap();
        assert_eq!(decoded, values);
    }

    #[test]
    fn q8_0_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q8_0, &[], 5).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q8_0)));
    }

    #[test]
    fn q8_0_hand_computed_block() {
        // d = 2.0 (exact fp16 0x4000). qs = [1, -1, 127, -128, 0, ...0].
        let mut block = vec![0u8; BLOCK_Q8_0_SIZE];
        block[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        block[2] = 1u8; // qs[0] = 1
        block[3] = (-1i8).cast_unsigned(); // qs[1] = -1
        block[4] = 127u8; // qs[2] = 127
        block[5] = (-128i8).cast_unsigned(); // qs[3] = -128
        let decoded = dequantize(GgmlType::Q8_0, &block, QK8_0 as u64).unwrap();
        assert_eq!(decoded.len(), QK8_0);
        assert_eq!(&decoded[0..4], &[2.0, -2.0, 254.0, -256.0]);
        assert!(decoded[4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q2_k_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q2K, &[], 100).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q2K)));
    }

    #[test]
    fn q3_k_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q3K, &[], 100).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q3K)));
    }

    #[test]
    fn q3_k_single_zero_block_decodes_without_panicking() {
        let block = vec![0u8; BLOCK_Q3_K_SIZE];
        let decoded = dequantize(GgmlType::Q3K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn q4_k_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q4K, &[], 100).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q4K)));
    }

    #[test]
    fn q4_k_single_zero_block_decodes_without_panicking() {
        let block = vec![0u8; BLOCK_Q4_K_SIZE];
        let decoded = dequantize(GgmlType::Q4K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| v == 0.0),
            "all-zero scales/quants must decode to all zeros"
        );
    }

    #[test]
    fn q4_k_hand_computed_single_value() {
        // Hand-works the C reference's arithmetic for one crafted byte
        // pattern: d=1.0 (exact fp16 0x3C00), dmin=0,
        // scales[0]=5 (sub-block 0's `sc`, j<4 branch: `scales[0] & 63`),
        // qs[0]'s low nibble=3. `get_scale_min_k4(0, scales)` reads
        // `(scales[0]&63, scales[4]&63)` = `(5, 0)` -> `d1=1.0*5=5.0,
        // m1=0`. First output element is `d1*(qs[0]&0xF) - m1 = 5*3 = 15.0`.
        // Every other scale/quant byte is 0, so every other output is 0.
        let mut block = vec![0u8; BLOCK_Q4_K_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        block[4] = 5; // scales[0]
        block[4 + K_SCALE_SIZE] = 3; // qs[0] low nibble = 3

        let decoded = dequantize(GgmlType::Q4K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!((decoded[0] - 15.0).abs() < 1e-4, "got {}", decoded[0]);
        assert!(
            decoded[1..].iter().all(|&v| v == 0.0),
            "only element 0 should be nonzero for this crafted block"
        );
    }

    #[test]
    fn q5_k_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q5K, &[], 100).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q5K)));
    }

    #[test]
    fn q5_k_single_zero_block_decodes_without_panicking() {
        let block = vec![0u8; BLOCK_Q5_K_SIZE];
        let decoded = dequantize(GgmlType::Q5K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| v == 0.0),
            "all-zero scales/quants must decode to all zeros"
        );
    }

    #[test]
    fn q5_k_high_bit_adds_16_before_scaling() {
        // Same hand-worked arithmetic as `q4_k_hand_computed_single_value`,
        // exercising the extra high bit `Q5_K` has: d=1.0, dmin=0, scales[0]=1
        // (d1=1.0), ql[0] low nibble=0, qh[0]'s bit `u1` (=1, the first
        // iteration's mask) set. Reference formula: `d1 * ((ql[0]&0xF) +
        // (qh[0]&u1 ? 16 : 0)) - m1` = `1.0 * (0 + 16) - 0 = 16.0` — without
        // the high bit this would decode to 0.0, so this specifically
        // proves the `qh` path (and that `qh` is correctly NOT windowed by
        // `j`, unlike `ql`) is wired up.
        let mut block = vec![0u8; BLOCK_Q5_K_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        block[4] = 1; // scales[0]
        let qh_offset = 4 + K_SCALE_SIZE;
        block[qh_offset] = 0x01; // qh[0], bit 0 set (u1 = 1 on the first iteration)

        let decoded = dequantize(GgmlType::Q5K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!((decoded[0] - 16.0).abs() < 1e-4, "got {}", decoded[0]);
        assert!(
            decoded[1..].iter().all(|&v| v == 0.0),
            "only element 0 should be nonzero for this crafted block"
        );
    }

    #[test]
    fn q6_k_rejects_non_multiple_of_block_size() {
        let err = dequantize(GgmlType::Q6K, &[], 100).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDequant(GgmlType::Q6K)));
    }

    #[test]
    fn q6_k_single_zero_block_decodes_without_panicking() {
        let block = vec![0u8; BLOCK_Q6_K_SIZE];
        let decoded = dequantize(GgmlType::Q6K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| v == 0.0),
            "all-zero scales/quants must decode to all zeros"
        );
    }

    #[test]
    fn q6_k_max_quant_bits_stay_finite_and_in_range() {
        // Every ql/qh bit set (max unsigned 6-bit quant, q=63 -> signed 31),
        // every scale byte 0x7F (max positive i8, 127), d = 1.0 exactly —
        // largest magnitude this format can produce, checked against a hand
        // computed bound rather than a golden reference value.
        let mut block = vec![0xFFu8; BLOCK_Q6_K_SIZE];
        for s in &mut block[192..208] {
            *s = 0x7F;
        }
        block[208..210].copy_from_slice(&1.0f32.to_bits().to_le_bytes()[..2]); // not exact fp16 1.0, just non-zero/finite
        let decoded = dequantize(GgmlType::Q6K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| v.abs() <= 31.0 * 127.0 * 2.0),
            "decoded values should stay within the format's max magnitude bound"
        );
    }

    #[test]
    fn q2_k_single_block_shape_and_range() {
        // One real-shaped block, checking only that the loop produces
        // exactly QK_K elements without panicking on the bit arithmetic. The
        // real correctness check runs against actual tensor bytes.
        let mut block = vec![0u8; BLOCK_Q2_K_SIZE];
        block[80..82].copy_from_slice(&1.0f32.to_bits().to_le_bytes()[..2]); // not exact fp16, just non-zero
        let decoded = dequantize(GgmlType::Q2K, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq2_xxs_single_block_shape_and_finiteness() {
        let mut block = vec![0u8; BLOCK_IQ2_XXS_SIZE];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let decoded = dequantize(GgmlType::Iq2Xxs, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn iq2_xxs_rejects_non_multiple_of_block_size() {
        let error = dequantize(GgmlType::Iq2Xxs, &[], 128).unwrap_err();
        assert!(matches!(
            error,
            GgufError::UnsupportedDequant(GgmlType::Iq2Xxs)
        ));
    }

    #[test]
    fn iq3_xxs_rejects_non_multiple_of_block_size() {
        let error = dequantize(GgmlType::Iq3Xxs, &[], 128).unwrap_err();
        assert!(matches!(
            error,
            GgufError::UnsupportedDequant(GgmlType::Iq3Xxs)
        ));
    }

    #[test]
    fn iq3_xxs_zero_d_decodes_to_all_zero() {
        // d=0 (the whole block is zero bytes) makes `db` zero regardless of
        // grid index/signs — every element should decode to exactly 0.0.
        let block = vec![0u8; BLOCK_IQ3_XXS_SIZE];
        let decoded = dequantize(GgmlType::Iq3Xxs, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn iq3_xxs_hand_computed_grid_zero_entry() {
        // Hand-works the C reference's arithmetic. d=1.0 (exact
        // fp16 0x3C00), every `qs`/`scales_and_signs` byte 0 (grid index 0
        // for every entry, `aux32=0` for every sub-block): `db = 1.0 *
        // (0.5 + 0) * 0.5 = 0.25`, `signs = KSIGNS_IQ2XS[0] = 0` (no sign
        // bits set, i.e. all-positive), `IQ3XXS_GRID[0] = 0x04040404`
        // (every byte 4). Every one of the 256 outputs should be
        // `0.25 * 4 * 1.0 = 1.0` — a useful case specifically BECAUSE grid
        // index 0 does NOT decode to zero (unlike the K-quant formats,
        // where an all-zero raw block trivially decodes to all zero — that
        // wouldn't exercise the grid lookup path at all here).
        let mut block = vec![0u8; BLOCK_IQ3_XXS_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let decoded = dequantize(GgmlType::Iq3Xxs, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| (v - 1.0).abs() < 1e-4),
            "expected every element == 1.0, got {:?}",
            &decoded[..8]
        );
    }

    #[test]
    fn iq2_s_rejects_non_multiple_of_block_size() {
        let error = dequantize(GgmlType::Iq2S, &[], 128).unwrap_err();
        assert!(matches!(
            error,
            GgufError::UnsupportedDequant(GgmlType::Iq2S)
        ));
    }

    #[test]
    fn iq2_s_zero_d_decodes_to_all_zero() {
        let block = vec![0u8; BLOCK_IQ2_S_SIZE];
        let decoded = dequantize(GgmlType::Iq2S, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn iq2_s_hand_computed_grid_zero_entry() {
        // Same reasoning as `iq3_xxs_hand_computed_grid_zero_entry`: grid
        // index 0 doesn't decode to zero here either. d=1.0 (fp16
        // 0x3C00), every other byte 0: `scale_byte=0` -> `db=[1.0*(0.5+0)*
        // 0.25, 1.0*(0.5+0)*0.25] = [0.125, 0.125]` (both nibbles equal, so
        // both entries of `db` come out the same regardless of which half
        // `l` picks). `grid_index=0` for every `l` (qs/qh all zero) ->
        // `IQ2S_GRID[0] = 0x0808080808080808` (every byte 8). `signs=0` ->
        // all-positive. Every one of the 256 outputs should be
        // `0.125 * 8 * 1.0 = 1.0`.
        let mut block = vec![0u8; BLOCK_IQ2_S_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let decoded = dequantize(GgmlType::Iq2S, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| (v - 1.0).abs() < 1e-4),
            "expected every element == 1.0, got {:?}",
            &decoded[..8]
        );
    }

    #[test]
    fn iq4_xs_rejects_non_multiple_of_block_size() {
        let error = dequantize(GgmlType::Iq4Xs, &[], 128).unwrap_err();
        assert!(matches!(
            error,
            GgufError::UnsupportedDequant(GgmlType::Iq4Xs)
        ));
    }

    #[test]
    fn iq4_xs_zero_d_decodes_to_all_zero() {
        let block = vec![0u8; BLOCK_IQ4_XS_SIZE];
        let decoded = dequantize(GgmlType::Iq4Xs, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn iq4_xs_hand_computed_codebook_zero_entry() {
        // Unlike the K-quant zero-block tests, `KVALUES_IQ4NL[0] = -127`
        // (the codebook's asymmetric, not centered on the all-zero index),
        // so this also needs a nonzero `d` to exercise the lookup, same
        // reasoning as the `IQ2_S`/`IQ3_XXS` grid-zero-entry tests above.
        // d=1.0 (fp16 0x3C00), every other byte 0: `ls_low=0, ls_high=0`
        // -> `ls=0` -> `dl = 1.0 * (0 - 32) = -32.0`. Every nibble index is
        // 0 -> `KVALUES_IQ4NL[0] = -127`. Every one of the 256 outputs
        // should be `-32.0 * -127.0 = 4064.0`.
        let mut block = vec![0u8; BLOCK_IQ4_XS_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let decoded = dequantize(GgmlType::Iq4Xs, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| (v - 4064.0).abs() < 1e-2),
            "expected every element == 4064.0, got {:?}",
            &decoded[..8]
        );
    }

    #[test]
    fn iq1_s_rejects_non_multiple_of_block_size() {
        let error = dequantize(GgmlType::Iq1S, &[], 100).unwrap_err();
        assert!(matches!(
            error,
            GgufError::UnsupportedDequant(GgmlType::Iq1S)
        ));
    }

    #[test]
    fn iq1_s_block_size_is_50_bytes() {
        // `block_iq1_s` in `ggml-common.h`: `ggml_half d` (2) + `qs[QK_K/8]`
        // (32) + `qh[QK_K/32]` as `uint16_t` (8 * 2 = 16) = 50, matching its
        // own `static_assert`.
        assert_eq!(BLOCK_IQ1_S_SIZE, 50);
    }

    #[test]
    fn iq1_s_all_zero_but_d_decodes_to_constant_negative_value() {
        // d=1.0 (fp16 0x3C00), every other byte 0. For every sub-block:
        // `qh=0` -> `dl = d*(2*0+1) = 1.0`, `delta = +IQ1S_DELTA = 0.125`
        // (bit 15 clear), and every grid index is
        // `qs[..]=0 | ((qh>>3l)&7)<<8 = 0`, i.e. `IQ1S_GRID[0]`, whose 8
        // bytes are all `0xff` = `-1` as `int8`. So every one of the 256
        // outputs is `1.0 * (-1 + 0.125) = -0.875` — a useful case
        // specifically BECAUSE grid index 0 does NOT decode to zero, same
        // reasoning as the `IQ2_S`/`IQ3_XXS`/`IQ4_XS` zero-entry tests.
        let mut block = vec![0u8; BLOCK_IQ1_S_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let decoded = dequantize(GgmlType::Iq1S, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));
        assert!(
            decoded.iter().all(|&v| (v - (-0.875)).abs() < 1e-4),
            "expected every element == -0.875, got {:?}",
            &decoded[..8]
        );
    }

    #[test]
    fn iq1_s_hand_computed_nonzero_scale_sign_and_grid_index() {
        // d=1.0, and only sub-block 0's `qh` and `qs[0]` are nonzero:
        // `qh = 0xB000` = `0b1011_0000_0000_0000`.
        //   - bits 12..14 = `0b011` = 3 -> `dl = d*(2*3+1) = 7.0`.
        //   - bit 15 set -> `delta = -IQ1S_DELTA = -0.125`.
        //   - bits 0..2 (used for l=0's grid index high bits) = 0.
        // `qs[0] = 1` (l=0 of sub-block 0) -> grid index `1 | (0<<8) = 1`,
        // `IQ1S_GRID[1] = 0xffffffffffffff01`, whose bytes little-endian are
        // `[1, -1, -1, -1, -1, -1, -1, -1]` as `int8`. So l=0's 8 outputs
        // are `7.0*(1-0.125)=6.125` then seven `7.0*(-1-0.125)=-7.875`.
        // l=1..3 of sub-block 0 read `qs[..]=0` and the same `(qh>>3l)&7`
        // bits, which are all 0 for `l=1,2,3` too (`0xB000`'s low 12 bits
        // are all 0) -> grid index 0 -> `IQ1S_GRID[0]` (all -1) -> every
        // one of those 24 outputs is `7.0*(-1-0.125) = -7.875`. Every other
        // sub-block (`ib=1..7`) is the same all-zero-but-d case as
        // `iq1_s_all_zero_but_d_decodes_to_constant_negative_value`
        // (`-0.875` each), since only sub-block 0's `qh`/`qs` were touched.
        let mut block = vec![0u8; BLOCK_IQ1_S_SIZE];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        block[34..36].copy_from_slice(&0xB000u16.to_le_bytes()); // qh[0]
        block[2] = 1; // qs[0]

        let decoded = dequantize(GgmlType::Iq1S, &block, QK_K as u64).unwrap();
        assert_eq!(decoded.len(), QK_K);
        assert!(decoded.iter().all(|v| v.is_finite()));

        let expected_l0 = [
            6.125, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875,
        ];
        for (i, &want) in expected_l0.iter().enumerate() {
            assert!(
                (decoded[i] - want).abs() < 1e-4,
                "index {i}: expected {want}, got {}",
                decoded[i]
            );
        }
        for (i, &v) in decoded[8..32].iter().enumerate() {
            assert!(
                (v - (-7.875)).abs() < 1e-4,
                "index {}: expected -7.875 (l=1..3 of sub-block 0), got {v}",
                i + 8
            );
        }
        for (i, &v) in decoded[32..].iter().enumerate() {
            assert!(
                (v - (-0.875)).abs() < 1e-4,
                "index {}: expected -0.875 (untouched sub-blocks), got {v}",
                i + 32
            );
        }
    }

    /// The packed length must be exactly what `dequantize` consumes: the
    /// same block arithmetic, not a second copy of it that can drift.
    #[test]
    fn packed_byte_len_matches_what_dequantize_requires() {
        for (ty, block) in [
            (GgmlType::Q8_0, QK8_0),
            (GgmlType::Q2K, QK_K),
            (GgmlType::Q3K, QK_K),
            (GgmlType::Q4K, QK_K),
            (GgmlType::Q5K, QK_K),
            (GgmlType::Q6K, QK_K),
            (GgmlType::Iq2Xxs, QK_K),
            (GgmlType::Iq2S, QK_K),
            (GgmlType::Iq3Xxs, QK_K),
            (GgmlType::Iq4Xs, QK_K),
            (GgmlType::Iq1S, QK_K),
        ] {
            let elements = (block * 3) as u64;
            let len = quantized_byte_len(ty, elements)
                .unwrap_or_else(|| panic!("{ty:?} has a known packed length"));
            // Exactly `len` bytes dequantize; one byte fewer must not.
            let raw = vec![0u8; usize::try_from(len).unwrap()];
            assert_eq!(
                dequantize(ty, &raw, elements)
                    .unwrap_or_else(|e| panic!("{ty:?} at exact length: {e}"))
                    .len(),
                usize::try_from(elements).unwrap(),
                "{ty:?}"
            );
            assert!(
                dequantize(ty, &raw[..raw.len() - 1], elements).is_err(),
                "{ty:?} must reject one byte short of its packed length"
            );
            // Padding on the end changes nothing about what is consumed.
            assert!(quantized_byte_len(ty, elements + 1).is_none(), "{ty:?}");
        }
    }

    #[test]
    fn packed_byte_len_is_none_for_types_with_no_layout() {
        assert!(quantized_byte_len(GgmlType::Unknown(999), 256).is_none());
    }
}
