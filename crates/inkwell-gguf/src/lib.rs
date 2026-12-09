//! Parser for GGUF file structure: header, key-value metadata, and
//! per-tensor info (name, shape, dtype, offset).
//!
//! This crate only parses *structure*. It never reads or dequantizes tensor
//! data; callers get back byte offsets into the file and are responsible
//! for actually fetching those bytes (streaming from SSD, mmap, etc).

pub mod byte_quota_cache;
mod dequant;
pub mod ds4_recipe;
mod error;
mod fp16;
mod ggml_type;
pub mod quant_metrics;
mod reader;
mod split;
pub mod tq_experimental;
mod value;
mod writer;

pub use byte_quota_cache::{ByteQuotaCache, ExpertKey, ExpertPrefetcher, ReadBatchStats};
pub use dequant::{dequantize, quantized_byte_len};
pub use error::GgufError;
pub use fp16::{f16_to_f32, f32_to_f16};
pub use ggml_type::GgmlType;
pub use split::{ExpertSliceLocation, GgufSplit, SplitTensorRef};
pub use value::GgufValue;
pub use writer::{GGUF_VERSION, GgufWriter};

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};

use inkwell_bytes::{GpuBytes, GpuBytesPool};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// One entry from a GGUF file's tensor-info section.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to the start of the data section (i.e. add
    /// `GgufFile::data_section_offset` to get an absolute file offset).
    pub offset: u64,
}

impl TensorInfo {
    /// Total element count across `shape`.
    ///
    /// Saturates to `u64::MAX` on overflow rather than wrapping, so a corrupt
    /// shape yields an obviously-wrong count that the length-vs-file-size
    /// checks reject, not a plausible-looking wrapped one.
    #[must_use]
    pub fn element_count(&self) -> u64 {
        self.shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(d))
    }

    /// Raw byte length of this tensor's data, for simple fixed-size element
    /// types. Returns `None` for block-quantized types — see
    /// `GgmlType::simple_element_size`.
    #[must_use]
    pub fn simple_byte_len(&self) -> Option<u64> {
        let elem_size = u64::try_from(self.ggml_type.simple_element_size()?).ok()?;
        Some(self.element_count().saturating_mul(elem_size))
    }
}

/// Converts a file-claimed length into a `usize` safe to allocate.
///
/// No real span can exceed the file it came from, so a larger claimed length
/// is corrupt input. Every allocation in this crate sized from file-supplied
/// metadata goes through this first.
///
/// # Errors
///
/// Returns `GgufError::ClaimedLengthTooLarge` if `len > total_file_len` or
/// `len` doesn't fit `usize` on this platform.
fn checked_alloc_len(len: u64, total_file_len: u64) -> Result<usize, GgufError> {
    if len > total_file_len {
        return Err(GgufError::ClaimedLengthTooLarge {
            claimed: len,
            file_len: total_file_len,
        });
    }
    usize::try_from(len).map_err(|_| GgufError::ClaimedLengthTooLarge {
        claimed: len,
        file_len: total_file_len,
    })
}

/// Byte span of `tensor`'s raw data, derived from file layout (the next
/// tensor's offset, or end-of-file for the last one) rather than from
/// per-type block-size knowledge. Unlike [`TensorInfo::simple_byte_len`],
/// this works for every tensor type, including block-quantized ones.
///
/// Subtraction saturates, so an offset past the end of the file yields `0`
/// rather than wrapping to a huge span.
#[must_use]
pub fn tensor_byte_span(file: &GgufFile, tensor: &TensorInfo, total_file_len: u64) -> u64 {
    let next_offset = file
        .tensors
        .iter()
        .map(|t| t.offset)
        .filter(|&o| o > tensor.offset)
        .min();
    match next_offset {
        Some(next) => next.saturating_sub(tensor.offset),
        None => total_file_len
            .saturating_sub(file.data_section_offset)
            .saturating_sub(tensor.offset),
    }
}

/// Reads `tensor`'s raw bytes using [`tensor_byte_span`], so it works for
/// block-quantized tensors too, leaving interpretation to the caller.
///
/// # Errors
///
/// Returns an I/O error if the claimed length exceeds the file
/// (`GgufError::ClaimedLengthTooLarge`, wrapped via `io::Error::other`) or
/// from seeking/reading `r`.
pub fn read_tensor_raw_span<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    total_file_len: u64,
) -> io::Result<Vec<u8>> {
    let len = tensor_byte_span(file, tensor, total_file_len);
    let alloc_len = checked_alloc_len(len, total_file_len).map_err(io::Error::other)?;
    let abs_offset = file.data_section_offset + tensor.offset;
    r.seek(SeekFrom::Start(abs_offset))?;
    let mut buf = vec![0u8; alloc_len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Reads `tensor`'s raw bytes and dequantizes them to `f32`, whatever its
/// `ggml_type`.
///
/// # Errors
///
/// Returns `GgufError::UnsupportedDequant` if no dequant function exists
/// yet for `tensor.ggml_type`, or an I/O/`GgufError` from the read itself.
pub fn read_and_dequantize_tensor<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    total_file_len: u64,
) -> Result<Vec<f32>, GgufError> {
    let raw = read_tensor_raw_span(r, file, tensor, total_file_len)?;
    dequantize(tensor.ggml_type, &raw, tensor.element_count())
}

/// Reads and dequantizes one expert's slice out of a `*_exps`-style tensor,
/// touching only that expert's bytes.
///
/// Experts are packed as the last, slowest-varying dimension — the
/// llama.cpp/GGUF convention, `shape == [in_dim, out_dim, num_experts]`.
/// Because they are packed contiguously and uniformly, one expert's byte
/// span is exactly `tensor_byte_span(tensor) / num_experts` for any element
/// type, however that span divides into quantization blocks internally.
///
/// # Errors
///
/// Returns `GgufError::NotExpertPacked` if `tensor.shape` isn't 3D,
/// `GgufError::ExpertIndexOutOfRange` if `expert_index >= num_experts`, or
/// any error `read_and_dequantize_tensor` could return.
pub fn read_and_dequantize_expert_slice<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    expert_index: usize,
    total_file_len: u64,
) -> Result<Vec<f32>, GgufError> {
    let (buf, elements_per_expert) =
        read_expert_slice_raw(r, file, tensor, expert_index, total_file_len)?;
    dequantize(tensor.ggml_type, &buf, elements_per_expert)
}

/// Same expert-slice addressing as [`read_and_dequantize_expert_slice`],
/// but returns `(raw_quantized_bytes, element_count)` without dequantizing,
/// for backends that fuse dequantization into their matmul kernel.
///
/// # Errors
///
/// Returns `GgufError::NotExpertPacked` if `tensor.shape` isn't 3D,
/// `GgufError::ExpertIndexOutOfRange` if `expert_index >= num_experts`, or
/// an I/O error from seeking/reading `r`.
pub fn read_expert_slice_raw<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    expert_index: usize,
    total_file_len: u64,
) -> Result<(Vec<u8>, u64), GgufError> {
    let [in_dim, out_dim, num_experts] = tensor.shape[..] else {
        return Err(GgufError::NotExpertPacked(tensor.shape.clone()));
    };
    // `num_experts == 0` also lands here, so the division below never sees
    // a zero divisor.
    if expert_index as u64 >= num_experts {
        return Err(GgufError::ExpertIndexOutOfRange {
            index: expert_index,
            num_experts,
        });
    }

    let elements_per_expert = in_dim.saturating_mul(out_dim);
    let total_span = tensor_byte_span(file, tensor, total_file_len);
    let bytes_per_expert = total_span / num_experts;
    let expert_byte_offset = u64::try_from(expert_index)
        .unwrap_or(0)
        .saturating_mul(bytes_per_expert);

    let abs_offset = file
        .data_section_offset
        .saturating_add(tensor.offset)
        .saturating_add(expert_byte_offset);
    r.seek(SeekFrom::Start(abs_offset))?;
    let alloc_len = checked_alloc_len(bytes_per_expert, total_file_len)?;
    let mut buf = vec![0u8; alloc_len];
    r.read_exact(&mut buf)?;

    Ok((buf, elements_per_expert))
}

/// Absolute `(offset, len)` byte span of one expert's slice inside the file,
/// using the same addressing as [`read_expert_slice_raw`]. Exposed so a
/// caller can issue readahead hints ahead of a batch of reads.
///
/// Returns `None` for any shape or index the read functions would reject.
#[must_use]
pub fn expert_slice_span(
    file: &GgufFile,
    tensor: &TensorInfo,
    expert_index: usize,
    total_file_len: u64,
) -> Option<(u64, u64)> {
    let [_, _, num_experts] = tensor.shape[..] else {
        return None;
    };
    if num_experts == 0 || expert_index as u64 >= num_experts {
        return None;
    }
    let bytes_per_expert = tensor_byte_span(file, tensor, total_file_len) / num_experts;
    let abs_offset = file
        .data_section_offset
        .saturating_add(tensor.offset)
        .saturating_add(
            u64::try_from(expert_index)
                .ok()?
                .saturating_mul(bytes_per_expert),
        );
    Some((abs_offset, bytes_per_expert))
}

/// Reads one expert slice directly into pooled, page-aligned storage.
/// Returns the same element count and byte contents as
/// [`read_expert_slice_raw`], but avoids the intermediate `Vec<u8>`.
///
/// # Errors
///
/// Returns the same GGUF validation and I/O errors as
/// [`read_expert_slice_raw`].
pub fn read_expert_slice_pooled<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    expert_index: usize,
    total_file_len: u64,
    pool: &GpuBytesPool,
) -> Result<(GpuBytes, u64), GgufError> {
    let [in_dim, out_dim, num_experts] = tensor.shape[..] else {
        return Err(GgufError::NotExpertPacked(tensor.shape.clone()));
    };
    if expert_index as u64 >= num_experts {
        return Err(GgufError::ExpertIndexOutOfRange {
            index: expert_index,
            num_experts,
        });
    }

    let elements_per_expert = in_dim.saturating_mul(out_dim);
    let total_span = tensor_byte_span(file, tensor, total_file_len);
    let bytes_per_expert = total_span / num_experts;
    let expert_byte_offset = u64::try_from(expert_index)
        .unwrap_or(0)
        .saturating_mul(bytes_per_expert);
    let abs_offset = file
        .data_section_offset
        .saturating_add(tensor.offset)
        .saturating_add(expert_byte_offset);
    r.seek(SeekFrom::Start(abs_offset))?;
    let alloc_len = checked_alloc_len(bytes_per_expert, total_file_len)?;
    let bytes = GpuBytes::from_reader_in(pool, r, alloc_len)?;
    Ok((bytes, elements_per_expert))
}

/// Reads `tensor`'s raw bytes out of `r`. Only supports fixed-size element
/// types (see [`TensorInfo::simple_byte_len`]); a block-quantized tensor
/// returns an `Unsupported` error rather than bytes that would be
/// misinterpreted.
///
/// # Errors
///
/// Returns `io::ErrorKind::Unsupported` for block-quantized tensor types,
/// or any I/O error from seeking/reading `r`.
pub fn read_tensor_bytes<R: Read + Seek>(
    r: &mut R,
    file: &GgufFile,
    tensor: &TensorInfo,
    total_file_len: u64,
) -> io::Result<Vec<u8>> {
    let len = tensor.simple_byte_len().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "{:?} is block-quantized; raw byte read not supported yet",
                tensor.ggml_type
            ),
        )
    })?;
    let alloc_len = checked_alloc_len(len, total_file_len).map_err(io::Error::other)?;
    let abs_offset = file.data_section_offset + tensor.offset;
    r.seek(SeekFrom::Start(abs_offset))?;
    let mut buf = vec![0u8; alloc_len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// A parsed GGUF file: header info, metadata key-value map, and tensor
/// index. Does not hold tensor data.
#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute byte offset in the file where the tensor data section
    /// begins. Each `TensorInfo::offset` is relative to this.
    pub data_section_offset: u64,
}

impl GgufFile {
    /// Parses header, metadata, and tensor info from `r`. Tensor bytes are
    /// addressed by absolute offset afterwards, not by reader position.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::BadMagic` if the file doesn't start with `GGUF`,
    /// `GgufError::UnsupportedValueType`/`NestedArray` on a metadata value
    /// this parser doesn't recognize, `GgufError::InvalidUtf8` on a
    /// non-UTF-8 string field, and `GgufError::Io` on any underlying read
    /// failure (including truncated input).
    pub fn parse<R: Read + Seek>(mut r: R) -> Result<Self, GgufError> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }

        let version = reader::read_u32_le(&mut r)?;
        let tensor_count = reader::read_u64_le(&mut r)?;
        let kv_count = reader::read_u64_le(&mut r)?;

        // Deliberately no `with_capacity` from the file-claimed counts: a
        // corrupt header claiming a billion entries would allocate before a
        // byte of real data is read. Growing on insert bounds memory by what
        // the file can actually supply.
        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = reader::read_string(&mut r)?;
            let value_type = reader::read_u32_le(&mut r)?;
            let value = reader::read_value(&mut r, value_type)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = reader::read_string(&mut r)?;
            let n_dims = reader::read_u32_le(&mut r)?;
            let mut shape = Vec::new();
            for _ in 0..n_dims {
                shape.push(reader::read_u64_le(&mut r)?);
            }
            let ggml_type = GgmlType::from_raw(reader::read_u32_le(&mut r)?);
            let offset = reader::read_u64_le(&mut r)?;
            tensors.push(TensorInfo {
                name,
                shape,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&a| a != 0)
            .unwrap_or(DEFAULT_ALIGNMENT);

        let pos = r.stream_position()?;
        let data_section_offset = pos.div_ceil(alignment) * alignment;

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_section_offset,
        })
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    #[must_use]
    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    #[must_use]
    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    #[must_use]
    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Some(*v),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::io::Write;

    /// Hand-assembles a minimal but structurally valid GGUF byte buffer:
    /// one metadata key (`general.alignment` = 32) and one tensor
    /// (`test.weight`, shape [4, 8], F32, offset 0).
    fn synthetic_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count

        write_string(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes()); // TYPE_U32
        buf.extend_from_slice(&32u32.to_le_bytes());

        write_string(&mut buf, "test.weight");
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // ggml_type = F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset

        buf
    }

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.write_all(s.as_bytes()).unwrap();
    }

    #[test]
    fn parses_header_metadata_and_tensor() {
        let bytes = synthetic_gguf();
        let file = GgufFile::parse(Cursor::new(bytes)).expect("should parse");

        assert_eq!(file.version, 3);
        assert_eq!(file.alignment, 32);
        assert_eq!(file.metadata_u64("general.alignment"), Some(32));

        let tensor = file.tensor("test.weight").expect("tensor present");
        assert_eq!(tensor.shape, vec![4, 8]);
        assert_eq!(tensor.ggml_type, GgmlType::F32);
        assert_eq!(tensor.offset, 0);
    }

    #[test]
    fn data_section_offset_is_alignment_rounded() {
        let bytes = synthetic_gguf();
        let file = GgufFile::parse(Cursor::new(bytes)).expect("should parse");
        assert_eq!(file.data_section_offset % file.alignment, 0);
        assert!(file.data_section_offset >= file.alignment);
    }

    #[test]
    fn reads_simple_tensor_bytes() {
        let mut bytes = synthetic_gguf();
        // Pad out to the data section, then write 32 f32s (4*8 elements)
        // for `test.weight`, each equal to its own index — easy to verify.
        let file = GgufFile::parse(Cursor::new(bytes.clone())).unwrap();
        bytes.resize(usize::try_from(file.data_section_offset).unwrap(), 0);
        for i in 0..32u32 {
            #[allow(clippy::cast_precision_loss)] // exact for i < 2^24
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let file = GgufFile::parse(Cursor::new(bytes.clone())).unwrap();
        let tensor = file.tensor("test.weight").unwrap();
        assert_eq!(tensor.element_count(), 32);
        assert_eq!(tensor.simple_byte_len(), Some(128));

        let total_file_len = u64::try_from(bytes.len()).unwrap();
        let mut cursor = Cursor::new(bytes);
        let raw = read_tensor_bytes(&mut cursor, &file, tensor, total_file_len).unwrap();
        let values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        #[allow(clippy::cast_precision_loss)] // exact for i < 2^24
        let expected: Vec<f32> = (0..32).map(|i| i as f32).collect();
        assert_eq!(values, expected);
    }

    /// Requires `models/OLMoE-1B-7B-0125-Q2_K.gguf` at the workspace root,
    /// which is gitignored; download with `hf download
    /// allenai/OLMoE-1B-7B-0125-GGUF OLMoE-1B-7B-0125-Q2_K.gguf --local-dir
    /// models`.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn dequantizes_a_real_q2_k_expert_tensor() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        let tensor = gguf
            .tensor("blk.0.ffn_gate_exps.weight")
            .expect("real Q2_K expert tensor present");
        assert_eq!(tensor.ggml_type, GgmlType::Q2K);
        assert_eq!(tensor.element_count(), 2048 * 1024 * 64);

        let mut reader = std::fs::File::open(&path).expect("reopen for random-access read");
        let decoded = read_and_dequantize_tensor(&mut reader, &gguf, tensor, total_file_len)
            .expect("dequantize real Q2_K tensor");

        assert_eq!(decoded.len() as u64, tensor.element_count());
        assert!(
            decoded.iter().all(|v| v.is_finite()),
            "no NaN/Inf in real weights"
        );
        assert!(
            decoded.iter().any(|&v| v != 0.0),
            "a real trained expert shouldn't dequantize to all zeros"
        );

        let (min, max) = decoded
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        #[allow(clippy::cast_precision_loss)] // element count, not a value needing exactness
        let mean: f32 = decoded.iter().sum::<f32>() / decoded.len() as f32;
        println!("Q2_K expert tensor: min={min:.4} max={max:.4} mean={mean:.6}");
        // Real transformer weights are small; a wider range would indicate a
        // bit-layout bug in dequantize_q2_k, not a large learned weight.
        assert!(
            min > -10.0 && max < 10.0,
            "decoded range looks wrong: [{min}, {max}]"
        );
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn dequantizes_a_real_q3_k_attention_tensor() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        let tensor = gguf
            .tensor("blk.0.attn_v.weight")
            .expect("real Q3_K attention tensor present");
        assert_eq!(tensor.ggml_type, GgmlType::Q3K);
        assert_eq!(tensor.element_count(), 2048 * 2048);

        let mut reader = std::fs::File::open(&path).expect("reopen for random-access read");
        let decoded = read_and_dequantize_tensor(&mut reader, &gguf, tensor, total_file_len)
            .expect("dequantize real Q3_K tensor");

        assert_eq!(decoded.len() as u64, tensor.element_count());
        assert!(
            decoded.iter().all(|v| v.is_finite()),
            "no NaN/Inf in real weights"
        );
        assert!(
            decoded.iter().any(|&v| v != 0.0),
            "a real trained tensor shouldn't decode to all zeros"
        );

        let (min, max) = decoded
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        #[allow(clippy::cast_precision_loss)]
        let mean: f32 = decoded.iter().sum::<f32>() / decoded.len() as f32;
        println!("Q3_K attn_v tensor: min={min:.4} max={max:.4} mean={mean:.6}");
        assert!(
            min > -10.0 && max < 10.0,
            "decoded range looks wrong: [{min}, {max}]"
        );
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/ (Q6_K output.weight)"]
    fn dequantizes_a_real_q6_k_output_tensor() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        let tensor = gguf
            .tensor("output.weight")
            .expect("real Q6_K output tensor present");
        assert_eq!(tensor.ggml_type, GgmlType::Q6K);

        let mut reader = std::fs::File::open(&path).expect("reopen for random-access read");
        let decoded = read_and_dequantize_tensor(&mut reader, &gguf, tensor, total_file_len)
            .expect("dequantize real Q6_K tensor");

        assert_eq!(decoded.len() as u64, tensor.element_count());
        assert!(
            decoded.iter().all(|v| v.is_finite()),
            "no NaN/Inf in real weights"
        );
        assert!(
            decoded.iter().any(|&v| v != 0.0),
            "a real trained tensor shouldn't decode to all zeros"
        );

        let (min, max) = decoded
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        #[allow(clippy::cast_precision_loss)]
        let mean: f32 = decoded.iter().sum::<f32>() / decoded.len() as f32;
        println!("Q6_K output.weight tensor: min={min:.4} max={max:.4} mean={mean:.6}");
        assert!(
            min > -10.0 && max < 10.0,
            "decoded range looks wrong: [{min}, {max}]"
        );
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn expert_slice_matches_full_tensor_decode() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        let tensor = gguf
            .tensor("blk.0.ffn_gate_exps.weight")
            .expect("real expert tensor present");
        assert_eq!(tensor.shape, vec![2048, 1024, 64]);

        let elements_per_expert = 2048 * 1024;
        let expert_index = 37; // not 0: catches an off-by-zero offset bug

        let mut full_reader = std::fs::File::open(&path).expect("reopen for full decode");
        let full = read_and_dequantize_tensor(&mut full_reader, &gguf, tensor, total_file_len)
            .expect("decode full tensor as ground truth");
        let expected =
            &full[expert_index * elements_per_expert..(expert_index + 1) * elements_per_expert];

        let mut slice_reader = std::fs::File::open(&path).expect("reopen for slice decode");
        let actual = read_and_dequantize_expert_slice(
            &mut slice_reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("decode single expert slice");

        assert_eq!(
            actual, expected,
            "expert-slice decode must match the same range of the full decode"
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = synthetic_gguf();
        bytes[0] = b'X';
        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, GgufError::BadMagic(_)));
    }

    /// A GGUF file may legitimately have zero tensors and zero metadata.
    #[test]
    fn parses_empty_file_with_zero_tensors_and_zero_metadata() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&0u64.to_le_bytes()); // kv_count

        let file = GgufFile::parse(Cursor::new(bytes)).expect("empty gguf should parse");
        assert_eq!(file.tensors.len(), 0);
        assert_eq!(file.metadata.len(), 0);
        assert_eq!(
            file.alignment, DEFAULT_ALIGNMENT,
            "falls back to default with no general.alignment key"
        );
    }

    #[test]
    fn rejects_truncated_file() {
        let mut bytes = synthetic_gguf();
        bytes.truncate(bytes.len() - 10); // cut off mid-tensor-info
        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(
            matches!(err, GgufError::Io(_)),
            "should surface as an I/O error, not panic"
        );
    }

    #[test]
    fn rejects_nested_arrays() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv_count

        write_string(&mut bytes, "weird_key");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // TYPE_ARRAY
        bytes.extend_from_slice(&9u32.to_le_bytes()); // element type: also TYPE_ARRAY
        bytes.extend_from_slice(&0u64.to_le_bytes()); // array len (irrelevant, rejected before reading it)

        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, GgufError::NestedArray));
    }

    #[test]
    fn rejects_unsupported_value_type() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());

        write_string(&mut bytes, "bogus_key");
        bytes.extend_from_slice(&255u32.to_le_bytes()); // not a real GGUF value type

        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedValueType(255)));
    }

    #[test]
    fn rejects_invalid_utf8_string() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());

        // The key itself is invalid UTF-8: length 1, byte 0xFF.
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.push(0xFF);
        bytes.extend_from_slice(&4u32.to_le_bytes()); // TYPE_U32
        bytes.extend_from_slice(&0u32.to_le_bytes());

        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidUtf8));
    }

    #[test]
    fn unknown_ggml_type_does_not_panic() {
        // Unknown tags are preserved rather than failing the parse: new
        // quant formats appear upstream faster than this crate tracks them.
        assert_eq!(GgmlType::from_raw(9999), GgmlType::Unknown(9999));
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn expert_slice_out_of_range_index_errors_instead_of_panicking() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        let tensor = gguf
            .tensor("blk.0.ffn_gate_exps.weight")
            .expect("real expert tensor present");

        let mut reader = std::fs::File::open(&path).expect("reopen");
        let err = read_and_dequantize_expert_slice(&mut reader, &gguf, tensor, 64, total_file_len)
            .expect_err("expert index 64 is out of range for a 64-expert tensor (valid: 0..63)");
        assert!(matches!(
            err,
            GgufError::ExpertIndexOutOfRange {
                index: 64,
                num_experts: 64
            }
        ));
    }

    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn expert_slice_on_non_3d_tensor_errors_instead_of_panicking() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat file").len();

        let gguf = {
            let f = std::fs::File::open(&path).expect("download the OLMoE GGUF file first");
            GgufFile::parse(std::io::BufReader::new(f)).expect("parse real gguf")
        };
        // attn_norm is 1D ([hidden_dim]), not the 3D [in,out,experts] shape
        // read_and_dequantize_expert_slice expects.
        let tensor = gguf
            .tensor("blk.0.attn_norm.weight")
            .expect("real 1D tensor present");

        let mut reader = std::fs::File::open(&path).expect("reopen");
        let err = read_and_dequantize_expert_slice(&mut reader, &gguf, tensor, 0, total_file_len)
            .expect_err("a 1D tensor is not expert-packed");
        assert!(matches!(err, GgufError::NotExpertPacked(_)));
    }

    /// A header claiming a huge `kv_count` must fail with an I/O error when
    /// the file runs out of bytes, not allocate from the claimed count.
    #[test]
    fn rejects_huge_claimed_kv_count_without_huge_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // kv_count: absurd
        // No more bytes: the first read_string() in the kv loop must fail
        // with an Io error rather than allocating first.
        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(
            matches!(err, GgufError::Io(_)),
            "should surface as an I/O error, not hang or OOM: {err:?}"
        );
    }

    #[test]
    fn rejects_huge_claimed_tensor_count_without_huge_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // tensor_count: absurd
        bytes.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        let err = GgufFile::parse(Cursor::new(bytes)).unwrap_err();
        assert!(
            matches!(err, GgufError::Io(_)),
            "should surface as an I/O error, not hang or OOM: {err:?}"
        );
    }

    /// `general.alignment = 0` must fall back to `DEFAULT_ALIGNMENT` rather
    /// than dividing by zero.
    #[test]
    fn zero_alignment_does_not_panic() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv_count

        write_string(&mut bytes, "general.alignment");
        bytes.extend_from_slice(&4u32.to_le_bytes()); // TYPE_U32
        bytes.extend_from_slice(&0u32.to_le_bytes()); // alignment = 0

        let file = GgufFile::parse(Cursor::new(bytes)).expect("must not panic on alignment=0");
        assert_eq!(file.alignment, DEFAULT_ALIGNMENT);
    }

    /// A tensor whose `offset` lies past the end of the file must not
    /// underflow `tensor_byte_span`'s subtraction.
    #[test]
    fn tensor_byte_span_with_offset_past_file_end_does_not_underflow() {
        let file = GgufFile {
            version: 3,
            metadata: HashMap::new(),
            tensors: vec![TensorInfo {
                name: "bad.weight".to_string(),
                shape: vec![4],
                ggml_type: GgmlType::F32,
                offset: 1_000_000, // past total_file_len below
            }],
            alignment: DEFAULT_ALIGNMENT,
            data_section_offset: 0,
        };
        let tensor = &file.tensors[0];
        let total_file_len = 100u64; // much smaller than tensor.offset

        let span = tensor_byte_span(&file, tensor, total_file_len);
        assert_eq!(
            span, 0,
            "an out-of-range offset should saturate to a zero span, not underflow"
        );

        // A zero span reads nothing, rather than allocating or panicking.
        let mut reader = Cursor::new(vec![0u8; 100]);
        let raw = read_tensor_raw_span(&mut reader, &file, tensor, total_file_len)
            .expect("zero-span read should succeed trivially, not allocate or panic");
        assert!(raw.is_empty());
    }

    /// A claimed length larger than the file must be rejected rather than
    /// allocated.
    #[test]
    fn checked_alloc_len_rejects_length_larger_than_file() {
        let err = checked_alloc_len(1_000_000, 100).unwrap_err();
        assert!(matches!(
            err,
            GgufError::ClaimedLengthTooLarge {
                claimed: 1_000_000,
                file_len: 100
            }
        ));
    }
}
