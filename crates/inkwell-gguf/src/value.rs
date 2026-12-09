/// A single GGUF metadata value, mirroring the spec's value type union.
/// Arrays are homogeneous; nesting is rejected at parse time rather than
/// modeled here.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// Best-effort conversion to `u64`, for metadata fields that are
    /// semantically unsigned but may be stored in any integer variant
    /// depending on the producer.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(u64::from(v)),
            GgufValue::U16(v) => Some(u64::from(v)),
            GgufValue::U32(v) => Some(u64::from(v)),
            GgufValue::U64(v) => Some(v),
            GgufValue::I8(v) if v >= 0 => Some(v.unsigned_abs().into()),
            GgufValue::I16(v) if v >= 0 => Some(v.unsigned_abs().into()),
            GgufValue::I32(v) if v >= 0 => Some(v.unsigned_abs().into()),
            GgufValue::I64(v) if v >= 0 => Some(v.unsigned_abs()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}
