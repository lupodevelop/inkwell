//! Minimal GGUF *writer*, the inverse of the parser in `lib.rs`.
//!
//! Scope is deliberately narrow: metadata key-values plus `F32` tensors.
//! That is exactly what a synthetic test model needs (quantization is the
//! thing under test elsewhere, not something a fixture generator should be
//! reimplementing), and nothing here knows about any particular
//! architecture — tensor names and metadata keys are the caller's business.
//!
//! Round-tripping is covered by the tests at the bottom: anything this
//! writes, [`crate::GgufFile::parse`] reads back with the same shapes,
//! offsets, and values.

use std::io::{self, Write};

use crate::{GGUF_MAGIC, GgufValue};

/// GGUF spec version this writer emits. Matches what the parser accepts and
/// what llama.cpp produces today.
pub const GGUF_VERSION: u32 = 3;

// Value type tags, mirroring `reader.rs`'s decoder side.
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

/// GGML type tag for `F32`, the only tensor encoding this writer emits.
const GGML_TYPE_F32: u32 = 0;

/// Accumulates metadata and `F32` tensors, then serializes them.
///
/// Metadata is written in insertion order; tensors likewise, each aligned to
/// the file's alignment inside the data section.
#[derive(Debug, Default)]
pub struct GgufWriter {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl GgufWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one metadata key-value pair.
    pub fn metadata(&mut self, key: impl Into<String>, value: GgufValue) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    /// Appends one `F32` tensor.
    ///
    /// `shape` is GGUF's `[ne0, ne1, ...]` ordering, fastest-varying first —
    /// so a row-major `[out_dim, in_dim]` weight matrix has
    /// `shape = [in_dim, out_dim]`. `data` is the flat row-major buffer, and
    /// its length must equal the product of `shape`.
    ///
    /// # Panics
    ///
    /// Panics if `data.len()` doesn't match the element count `shape` implies.
    pub fn tensor_f32(
        &mut self,
        name: impl Into<String>,
        shape: Vec<u64>,
        data: Vec<f32>,
    ) -> &mut Self {
        let name = name.into();
        let expected = shape.iter().product::<u64>();
        assert_eq!(
            u64::try_from(data.len()).unwrap_or(u64::MAX),
            expected,
            "tensor {name}: data length {} does not match shape {shape:?}",
            data.len()
        );
        self.tensors.push((name, shape, data));
        self
    }

    /// Serializes header, metadata, tensor info, and tensor data to `w`.
    ///
    /// `general.alignment` is emitted explicitly as [`crate::DEFAULT_ALIGNMENT`]
    /// rather than left implicit, so the reader never has to guess.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from writing to `w`.
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let alignment = crate::DEFAULT_ALIGNMENT;

        // Tensor data offsets are relative to the start of the data section
        // and each is alignment-rounded, exactly as the parser's
        // `tensor_byte_span` assumes when it derives a span from the *next*
        // tensor's offset.
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cursor = 0u64;
        for (_, _, data) in &self.tensors {
            offsets.push(cursor);
            let len = u64::try_from(data.len()).unwrap_or(u64::MAX) * 4;
            cursor = (cursor + len).div_ceil(alignment) * alignment;
        }
        let data_section_len = cursor;

        w.write_all(&GGUF_MAGIC)?;
        w.write_all(&GGUF_VERSION.to_le_bytes())?;
        w.write_all(&(self.tensors.len() as u64).to_le_bytes())?;
        // +1 for the `general.alignment` key written below.
        w.write_all(&((self.metadata.len() + 1) as u64).to_le_bytes())?;

        write_string(w, "general.alignment")?;
        write_value(w, &GgufValue::U32(u32::try_from(alignment).unwrap_or(32)))?;
        for (key, value) in &self.metadata {
            write_string(w, key)?;
            write_value(w, value)?;
        }

        for ((name, shape, _), &offset) in self.tensors.iter().zip(&offsets) {
            write_string(w, name)?;
            w.write_all(&(u32::try_from(shape.len()).unwrap_or(0)).to_le_bytes())?;
            for &d in shape {
                w.write_all(&d.to_le_bytes())?;
            }
            w.write_all(&GGML_TYPE_F32.to_le_bytes())?;
            w.write_all(&offset.to_le_bytes())?;
        }

        // Pad from the end of the tensor-info section to the aligned start of
        // the data section — the same rounding `GgufFile::parse` applies.
        let header_len = self.header_len(alignment);
        let data_start = header_len.div_ceil(alignment) * alignment;
        write_zeros(w, data_start - header_len)?;

        let mut written = 0u64;
        for ((_, _, data), &offset) in self.tensors.iter().zip(&offsets) {
            write_zeros(w, offset - written)?;
            for &v in data {
                w.write_all(&v.to_le_bytes())?;
            }
            written = offset + u64::try_from(data.len()).unwrap_or(u64::MAX) * 4;
        }
        write_zeros(w, data_section_len - written)?;

        w.flush()
    }

    /// Byte length of everything before the data-section alignment padding.
    fn header_len(&self, _alignment: u64) -> u64 {
        let mut len = 4 + 4 + 8 + 8; // magic, version, tensor_count, kv_count
        len += string_len("general.alignment") + 4 + 4; // key, type tag, u32
        for (key, value) in &self.metadata {
            len += string_len(key) + 4 + value_len(value);
        }
        for (name, shape, _) in &self.tensors {
            len += string_len(name)
                + 4
                + 8 * u64::try_from(shape.len()).unwrap_or(0)
                + 4 // ggml type
                + 8; // offset
        }
        len
    }
}

fn string_len(s: &str) -> u64 {
    8 + u64::try_from(s.len()).unwrap_or(0)
}

/// Serialized length of a value's *payload*, excluding its type tag.
fn value_len(v: &GgufValue) -> u64 {
    match v {
        GgufValue::U8(_) | GgufValue::I8(_) | GgufValue::Bool(_) => 1,
        GgufValue::U16(_) | GgufValue::I16(_) => 2,
        GgufValue::U32(_) | GgufValue::I32(_) | GgufValue::F32(_) => 4,
        GgufValue::U64(_) | GgufValue::I64(_) | GgufValue::F64(_) => 8,
        GgufValue::String(s) => string_len(s),
        // element type tag + count + payloads (element tags are not repeated)
        GgufValue::Array(items) => 4 + 8 + items.iter().map(value_len).sum::<u64>(),
    }
}

fn write_zeros<W: Write>(w: &mut W, n: u64) -> io::Result<()> {
    const ZEROS: [u8; 64] = [0u8; 64];
    let mut left = n;
    while left > 0 {
        let chunk = usize::try_from(left.min(64)).unwrap_or(64);
        w.write_all(&ZEROS[..chunk])?;
        left -= chunk as u64;
    }
    Ok(())
}

fn write_string<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

/// Writes a value's type tag followed by its payload.
fn write_value<W: Write>(w: &mut W, v: &GgufValue) -> io::Result<()> {
    w.write_all(&value_type_tag(v).to_le_bytes())?;
    write_value_payload(w, v)
}

fn value_type_tag(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => TYPE_U8,
        GgufValue::I8(_) => TYPE_I8,
        GgufValue::U16(_) => TYPE_U16,
        GgufValue::I16(_) => TYPE_I16,
        GgufValue::U32(_) => TYPE_U32,
        GgufValue::I32(_) => TYPE_I32,
        GgufValue::F32(_) => TYPE_F32,
        GgufValue::Bool(_) => TYPE_BOOL,
        GgufValue::String(_) => TYPE_STRING,
        GgufValue::Array(_) => TYPE_ARRAY,
        GgufValue::U64(_) => TYPE_U64,
        GgufValue::I64(_) => TYPE_I64,
        GgufValue::F64(_) => TYPE_F64,
    }
}

fn write_value_payload<W: Write>(w: &mut W, v: &GgufValue) -> io::Result<()> {
    match v {
        GgufValue::U8(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::I8(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::U16(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::I16(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::U32(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::I32(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::F32(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::U64(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::I64(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::F64(x) => w.write_all(&x.to_le_bytes()),
        GgufValue::Bool(x) => w.write_all(&[u8::from(*x)]),
        GgufValue::String(s) => write_string(w, s),
        GgufValue::Array(items) => {
            // The reader takes one element type tag then `len` bare payloads;
            // an empty array has no elements to infer a tag from, so it is
            // written as an empty array of U32 rather than rejected.
            let elem_tag = items.first().map_or(TYPE_U32, value_type_tag);
            w.write_all(&elem_tag.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_value_payload(w, item)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgmlType, GgufFile, read_tensor_bytes};
    use std::io::Cursor;

    #[test]
    fn round_trips_metadata_and_tensors_through_the_parser() {
        let mut w = GgufWriter::new();
        w.metadata("tiny.block_count", GgufValue::U32(4))
            .metadata("tiny.eps", GgufValue::F32(1e-6))
            .metadata("tiny.name", GgufValue::String("tiny".into()))
            .metadata(
                "tiny.pattern",
                GgufValue::Array(vec![
                    GgufValue::Bool(true),
                    GgufValue::Bool(false),
                    GgufValue::Bool(true),
                ]),
            );
        // Two tensors, so the second exercises the alignment padding between
        // them (6 f32 = 24 bytes, rounded up to 32).
        #[allow(clippy::cast_precision_loss)] // tiny loop bound, exact in f32
        let a: Vec<f32> = (0..6).map(|i| i as f32 * 0.5).collect();
        #[allow(clippy::cast_precision_loss)] // tiny loop bound, exact in f32
        let b: Vec<f32> = (0..12).map(|i| -(i as f32)).collect();
        w.tensor_f32("a.weight", vec![3, 2], a.clone());
        w.tensor_f32("b.weight", vec![4, 3], b.clone());

        let mut bytes = Vec::new();
        w.write_to(&mut bytes).expect("write should succeed");

        let file = GgufFile::parse(Cursor::new(bytes.clone())).expect("parse should succeed");
        assert_eq!(file.version, GGUF_VERSION);
        assert_eq!(file.metadata_u64("tiny.block_count"), Some(4));
        assert_eq!(file.metadata_f32("tiny.eps"), Some(1e-6));
        assert_eq!(file.metadata_str("tiny.name"), Some("tiny"));
        assert!(matches!(
            file.metadata.get("tiny.pattern"),
            Some(GgufValue::Array(items)) if items.len() == 3
        ));

        let total = u64::try_from(bytes.len()).unwrap();
        let mut cursor = Cursor::new(bytes);
        for (name, expect) in [("a.weight", &a), ("b.weight", &b)] {
            let t = file.tensor(name).expect("tensor present");
            assert_eq!(t.ggml_type, GgmlType::F32);
            let raw = read_tensor_bytes(&mut cursor, &file, t, total).expect("read");
            let got: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(&got, expect, "{name}");
        }
        assert_eq!(file.tensor("a.weight").unwrap().shape, vec![3, 2]);
        assert_eq!(file.tensor("b.weight").unwrap().shape, vec![4, 3]);
    }

    /// `tensor_byte_span` derives a tensor's length from the *next* tensor's
    /// offset, so alignment padding must not make a span look longer than the
    /// tensor really is in a way that breaks dequantization.
    #[test]
    fn spans_cover_at_least_the_declared_data() {
        let mut w = GgufWriter::new();
        w.tensor_f32("x", vec![5], vec![1.0; 5]);
        w.tensor_f32("y", vec![5], vec![2.0; 5]);
        let mut bytes = Vec::new();
        w.write_to(&mut bytes).unwrap();
        let total = u64::try_from(bytes.len()).unwrap();
        let file = GgufFile::parse(Cursor::new(bytes)).unwrap();
        for name in ["x", "y"] {
            let t = file.tensor(name).unwrap();
            assert!(crate::tensor_byte_span(&file, t, total) >= 20, "{name}");
        }
    }
}
