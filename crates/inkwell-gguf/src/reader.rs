//! Little-endian primitive readers and the GGUF value-type union decoder.
//! GGUF is little-endian throughout.

use std::io::Read;

use crate::error::GgufError;
use crate::value::GgufValue;

// GGUF metadata value type tags (from the GGUF spec).
const TYPE_U8: u32 = 0;
const TYPE_I8: u32 = 1;
const TYPE_U16: u32 = 2;
const TYPE_I16: u32 = 3;
const TYPE_U32: u32 = 4;
const TYPE_I32: u32 = 5;
const TYPE_F32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_U64: u32 = 10;
const TYPE_I64: u32 = 11;
const TYPE_F64: u32 = 12;

pub(crate) fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

pub(crate) fn read_i8<R: Read>(r: &mut R) -> Result<i8, GgufError> {
    // Reinterpreting cast: a raw byte becoming a signed byte, not a numeric
    // conversion.
    #[allow(clippy::cast_possible_wrap)]
    Ok(read_u8(r)? as i8)
}

macro_rules! read_le {
    ($name:ident, $ty:ty) => {
        pub(crate) fn $name<R: Read>(r: &mut R) -> Result<$ty, GgufError> {
            let mut buf = [0u8; core::mem::size_of::<$ty>()];
            r.read_exact(&mut buf)?;
            Ok(<$ty>::from_le_bytes(buf))
        }
    };
}

read_le!(read_u16_le, u16);
read_le!(read_i16_le, i16);
read_le!(read_u32_le, u32);
read_le!(read_i32_le, i32);
read_le!(read_u64_le, u64);
read_le!(read_i64_le, i64);
read_le!(read_f32_le, f32);
read_le!(read_f64_le, f64);

pub(crate) fn read_bool<R: Read>(r: &mut R) -> Result<bool, GgufError> {
    Ok(read_u8(r)? != 0)
}

/// A GGUF string is a `u64` byte length followed by that many UTF-8 bytes
/// (no null terminator).
pub(crate) fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64_le(r)?;
    let mut buf = vec![0u8; usize::try_from(len).unwrap_or(usize::MAX)];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

/// Reads one value of the given type tag. Arrays recurse into
/// `read_scalar_value` for their element type; an array of arrays is
/// rejected, since the spec is ambiguous about how it should nest.
pub(crate) fn read_value<R: Read>(r: &mut R, value_type: u32) -> Result<GgufValue, GgufError> {
    if value_type == TYPE_ARRAY {
        let elem_type = read_u32_le(r)?;
        if elem_type == TYPE_ARRAY {
            return Err(GgufError::NestedArray);
        }
        let len = read_u64_le(r)?;
        let mut items = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
        for _ in 0..len {
            items.push(read_value(r, elem_type)?);
        }
        return Ok(GgufValue::Array(items));
    }
    read_scalar_value(r, value_type)
}

fn read_scalar_value<R: Read>(r: &mut R, value_type: u32) -> Result<GgufValue, GgufError> {
    Ok(match value_type {
        TYPE_U8 => GgufValue::U8(read_u8(r)?),
        TYPE_I8 => GgufValue::I8(read_i8(r)?),
        TYPE_U16 => GgufValue::U16(read_u16_le(r)?),
        TYPE_I16 => GgufValue::I16(read_i16_le(r)?),
        TYPE_U32 => GgufValue::U32(read_u32_le(r)?),
        TYPE_I32 => GgufValue::I32(read_i32_le(r)?),
        TYPE_F32 => GgufValue::F32(read_f32_le(r)?),
        TYPE_BOOL => GgufValue::Bool(read_bool(r)?),
        TYPE_STRING => GgufValue::String(read_string(r)?),
        TYPE_U64 => GgufValue::U64(read_u64_le(r)?),
        TYPE_I64 => GgufValue::I64(read_i64_le(r)?),
        TYPE_F64 => GgufValue::F64(read_f64_le(r)?),
        other => return Err(GgufError::UnsupportedValueType(other)),
    })
}
