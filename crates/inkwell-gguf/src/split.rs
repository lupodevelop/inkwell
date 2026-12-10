//! Opens a llama.cpp *split* GGUF set — several sibling files sharing one
//! logical model, named `*-NNNNN-of-MMMMM.gguf` — as a single logical file.
//!
//! llama.cpp's `gguf-split` tool puts all metadata on one shard (usually the
//! first) and spreads tensors across the rest, each carrying only the
//! `split.no` / `split.count` / `split.tensors.count` bookkeeping keys. This
//! module never reads a shard's tensor *data* on open: [`GgufFile::parse`]
//! only touches the header/metadata/tensor-info region, so opening even a
//! many-GB shard costs bytes, not gigabytes. Tensor bytes are read lazily,
//! one span at a time, via [`read_tensor_raw_span`].

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::GgufError;
use inkwell_bytes::GpuBytes;

use crate::{
    GgufFile, GgufValue, TensorInfo, checked_alloc_len, dequantize, read_tensor_raw_span,
    tensor_byte_span,
};

/// Starts a read-phase timer, or `None` when per-token attribution is off
/// (`INKWELL_ATTRIB` unset) — in which case no clock is read at all.
fn read_probe_at() -> Option<std::time::Instant> {
    inkwell_telemetry::attrib::enabled().then(std::time::Instant::now)
}

/// Microseconds since [`read_probe_at`], or `0.0` when attribution is off.
fn read_probe_us(started: Option<std::time::Instant>) -> f64 {
    started.map_or(0.0, inkwell_telemetry::attrib::elapsed_us)
}

/// Where one indexed tensor lives: which shard, and its parsed info.
#[derive(Debug, Clone, Copy)]
pub struct SplitTensorRef<'a> {
    pub path: &'a Path,
    pub shard_index: usize,
    pub info: &'a TensorInfo,
}

/// Where one expert slice physically lives, derived from the tensor index
/// alone. Everything a positioned read needs, and nothing that borrows the
/// split — so a background reader can hold it.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct ExpertSliceLocation {
    /// Which shard file the slice is in.
    pub shard_index: usize,
    /// Absolute byte offset within that shard.
    pub offset: u64,
    /// Bytes to read: the exact packed length where it is known, and the
    /// span otherwise.
    pub len: usize,
    /// Elements in this one slice.
    pub elements: u64,
}

/// A llama.cpp split GGUF set, opened as one logical model.
///
/// Holds each shard's parsed [`GgufFile`] (header/metadata/tensor-info only,
/// never tensor bytes), merged metadata, and a tensor-name index resolving
/// to `(shard, tensor)`. Single-file models keep using [`GgufFile`] directly;
/// this type is purely additive.
#[derive(Debug)]
pub struct GgufSplit {
    shard_paths: Vec<PathBuf>,
    /// One descriptor per shard, opened once: on a network filesystem an
    /// `open` per read costs milliseconds, more than the read itself.
    files: Vec<Arc<File>>,
    file_lens: Vec<u64>,
    shards: Vec<GgufFile>,
    metadata: HashMap<String, GgufValue>,
    index: HashMap<String, (usize, usize)>,
}

impl GgufSplit {
    /// Opens a split set by discovering sibling shards from `first_shard`'s
    /// filename, following the `*-NNNNN-of-MMMMM.gguf` convention. The shard
    /// count comes from the filename itself (the `of-MMMMM` part), not from
    /// any shard's metadata, so a missing sibling is caught before a byte of
    /// any shard is read.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::SplitFilenamePattern` if `first_shard`'s name
    /// doesn't match the convention, `GgufError::SplitSiblingMissing` if a
    /// sibling file doesn't exist, or any error [`Self::open_shards`] can
    /// return.
    pub fn open(first_shard: impl AsRef<Path>) -> Result<Self, GgufError> {
        let paths = discover_sibling_paths(first_shard.as_ref())?;
        Self::open_shards(paths)
    }

    /// Opens a split set from an explicit, caller-provided list of shard
    /// paths, in the order given. No filename convention is required.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::Io` if a shard can't be opened, any
    /// `GgufFile::parse` error on a malformed shard,
    /// `GgufError::DuplicateTensorName` if the same tensor name appears in
    /// more than one shard, `GgufError::SplitTensorCountMismatch` if the
    /// indexed tensor count disagrees with a shard's `split.tensors.count`,
    /// or `GgufError::SplitCountMismatch` if the number of shards opened
    /// disagrees with a shard's `split.count`.
    pub fn open_shards(paths: Vec<PathBuf>) -> Result<Self, GgufError> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut file_lens = Vec::with_capacity(paths.len());
        for path in &paths {
            let file = File::open(path)?;
            file_lens.push(file.metadata()?.len());
            shards.push(GgufFile::parse(BufReader::new(&file))?);
            files.push(Arc::new(file));
        }

        // Merged metadata: first shard to declare a key wins. `split.no` is
        // deliberately excluded — it's per-shard bookkeeping, not model
        // metadata, and merging it would just pick one shard's index at
        // random.
        let mut metadata = HashMap::new();
        for shard in &shards {
            for (key, value) in &shard.metadata {
                if key == "split.no" {
                    continue;
                }
                metadata.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }

        let mut index = HashMap::new();
        for (shard_index, shard) in shards.iter().enumerate() {
            for (tensor_index, tensor) in shard.tensors.iter().enumerate() {
                if index
                    .insert(tensor.name.clone(), (shard_index, tensor_index))
                    .is_some()
                {
                    return Err(GgufError::DuplicateTensorName(tensor.name.clone()));
                }
            }
        }

        if let Some(declared) = metadata
            .get("split.tensors.count")
            .and_then(GgufValue::as_u64)
        {
            let found = index.len() as u64;
            if found != declared {
                return Err(GgufError::SplitTensorCountMismatch { declared, found });
            }
        }

        let declared_shard_count = shards
            .iter()
            .find_map(|s| s.metadata.get("split.count"))
            .and_then(GgufValue::as_u64);
        if let Some(declared) = declared_shard_count {
            let found = shards.len() as u64;
            if found != declared {
                return Err(GgufError::SplitCountMismatch { declared, found });
            }
        }

        Ok(Self {
            shard_paths: paths,
            files,
            file_lens,
            shards,
            metadata,
            index,
        })
    }

    /// A `Read + Seek` view over shard `shard`, starting at offset 0. On unix
    /// it reads through the shard's shared descriptor with `pread`, so views
    /// never disturb each other's position; elsewhere it reopens the file.
    #[cfg_attr(unix, allow(clippy::unnecessary_wraps))] // fallible off unix
    fn reader(&self, shard: usize) -> Result<impl Read + Seek + use<>, GgufError> {
        #[cfg(unix)]
        {
            Ok(crate::byte_quota_cache::PositionedFile {
                file: Arc::clone(&self.files[shard]),
                position: 0,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(File::open(&self.shard_paths[shard])?)
        }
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

    #[must_use]
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Total distinct tensor names indexed across all shards.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    /// Resolves a tensor name to the shard that holds it and its parsed
    /// info. Returns `None` if no shard declares this tensor.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<SplitTensorRef<'_>> {
        let &(shard_index, tensor_index) = self.index.get(name)?;
        Some(SplitTensorRef {
            path: &self.shard_paths[shard_index],
            shard_index,
            info: &self.shards[shard_index].tensors[tensor_index],
        })
    }

    /// Reads one tensor's raw bytes, opening only its owning shard and
    /// issuing a positioned read of that tensor's span — never the whole
    /// shard. Interpretation (dequantization) is the caller's job, exactly
    /// as with [`crate::read_tensor_raw_span`].
    ///
    /// # Errors
    ///
    /// Returns `GgufError::TensorNotFound` if `name` isn't indexed, or an
    /// I/O error from opening/seeking/reading the owning shard.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let mut reader = self.reader(tensor_ref.shard_index)?;
        let bytes = read_tensor_raw_span(&mut reader, shard, tensor_ref.info, total_file_len)?;
        Ok(bytes)
    }

    /// One expert's slice of a 3D `[in_dim, out_dim, num_experts]` tensor as
    /// **raw, still-quantized bytes**, plus that slice's element count — the
    /// undequantized half of [`Self::read_and_dequantize_expert_slice`], for
    /// a caller that will hand the bytes straight to a quantized GPU kernel.
    ///
    /// The returned buffer is trimmed to the slice's exact packed length
    /// (see [`crate::quantized_byte_len`]) when that is known, so a kernel
    /// deriving its row count from the buffer length is not thrown off by
    /// GGUF's inter-tensor alignment padding.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_and_dequantize_expert_slice`], minus the
    /// dequantization failures.
    pub fn read_expert_slice_bytes(
        &self,
        name: &str,
        expert_index: usize,
    ) -> Result<(Vec<u8>, u64), GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let info = tensor_ref.info;
        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let mut reader = self.reader(tensor_ref.shard_index)?;
        let (mut raw, elements) =
            crate::read_expert_slice_raw(&mut reader, shard, info, expert_index, total_file_len)?;
        trim_to_packed_len(&mut raw, info.ggml_type, elements);
        Ok((raw, elements))
    }

    /// A whole tensor's raw, still-quantized bytes, trimmed to its exact
    /// packed length — [`Self::read_tensor_bytes`] without the alignment
    /// padding [`crate::tensor_byte_span`] leaves on the end.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_tensor_bytes`].
    pub fn read_tensor_bytes_packed(&self, name: &str) -> Result<(Vec<u8>, u64), GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let ggml_type = tensor_ref.info.ggml_type;
        let elements = tensor_ref.info.element_count();
        let mut raw = self.read_tensor_bytes(name)?;
        trim_to_packed_len(&mut raw, ggml_type, elements);
        Ok((raw, elements))
    }

    /// [`Self::read_tensor_bytes_packed`] reading **directly into
    /// page-aligned [`GpuBytes`]**, with no intermediate `Vec<u8>`.
    ///
    /// The two-step form costs twice the tensor's size in transient RSS
    /// while both buffers are live — 926 MB for a 463 MB `output.weight` —
    /// which is memory no cache budget can see. Here the exact packed
    /// length is computed first and read once.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_tensor_bytes_packed`].
    pub fn read_tensor_gpu_bytes(&self, name: &str) -> Result<(GpuBytes, u64), GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let info = tensor_ref.info;
        let elements = info.element_count();
        // Locating the slice and positioning the reader are the per-miss fixed cost;
        // `from_reader` is the transfer. Timed apart so a profile can say
        // which of the two a change would remove (`INKWELL_ATTRIB`).
        let t_open = read_probe_at();
        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let span = tensor_byte_span(shard, info, total_file_len);
        let len = packed_or_span(info.ggml_type, elements, span);
        let alloc_len = checked_alloc_len(len, total_file_len)?;
        let mut reader = self.reader(tensor_ref.shard_index)?;
        let abs_offset = shard.data_section_offset.saturating_add(info.offset);
        reader.seek(SeekFrom::Start(abs_offset))?;
        let open_us = read_probe_us(t_open);
        let t_read = read_probe_at();
        let bytes = GpuBytes::from_reader(&mut reader, alloc_len)?;
        inkwell_telemetry::attrib::add_read(read_probe_us(t_read), open_us, bytes.len() as u64);
        Ok((bytes, elements))
    }

    /// [`Self::read_expert_slice_bytes`] reading directly into page-aligned
    /// [`GpuBytes`]; see [`Self::read_tensor_gpu_bytes`] for why.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_expert_slice_bytes`].
    pub fn read_expert_slice_gpu_bytes(
        &self,
        name: &str,
        expert_index: usize,
    ) -> Result<(GpuBytes, u64), GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let t_open = read_probe_at();
        let location = self
            .expert_slice_location(name, expert_index)
            .ok_or_else(|| GgufError::NotExpertPacked(tensor_ref.info.shape.clone()))?;
        let mut reader = self.reader(tensor_ref.shard_index)?;
        reader.seek(SeekFrom::Start(location.offset))?;
        let open_us = read_probe_us(t_open);
        let t_read = read_probe_at();
        let bytes = GpuBytes::from_reader(&mut reader, location.len)?;
        inkwell_telemetry::attrib::add_read(read_probe_us(t_read), open_us, bytes.len() as u64);
        Ok((bytes, location.elements))
    }

    /// Where one expert slice lives on disk, without reading it.
    ///
    /// This is the single source of truth for expert-slice addressing:
    /// [`Self::read_expert_slice_gpu_bytes`] reads exactly what this
    /// returns, so a speculative reader working from a location and the
    /// demand path working from the tensor name cannot disagree about which
    /// bytes an expert is.
    ///
    /// [`None`] for anything the read path would also reject: an unindexed
    /// name, a shape that isn't expert-packed, an out-of-range index, or a
    /// span the file is too short to hold.
    #[must_use]
    pub fn expert_slice_location(
        &self,
        name: &str,
        expert_index: usize,
    ) -> Option<ExpertSliceLocation> {
        let tensor_ref = self.tensor(name)?;
        let info = tensor_ref.info;
        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let (offset, span) = crate::expert_slice_span(shard, info, expert_index, total_file_len)?;
        let elements = info
            .shape
            .first()
            .copied()
            .unwrap_or(0)
            .saturating_mul(info.shape.get(1).copied().unwrap_or(0));
        let len = packed_or_span(info.ggml_type, elements, span);
        Some(ExpertSliceLocation {
            shard_index: tensor_ref.shard_index,
            offset,
            len: checked_alloc_len(len, total_file_len).ok()?,
            elements,
        })
    }

    /// Reads and dequantizes a whole tensor by name, whatever its `ggml_type`.
    ///
    /// Intended for tensors small enough to hold fully in `f32` — a resident
    /// attention/router/shortconv/FFN tensor, not `token_embd`/`output`
    /// (~463 MB quantized, ~3.3 GB each as `f32`). For those, dequantize a
    /// single row at a time with [`Self::read_and_dequantize_matrix_row`]
    /// instead of calling this.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::TensorNotFound` if `name` isn't indexed,
    /// `GgufError::UnsupportedDequant` if no dequant function exists yet for
    /// its type, or an I/O error from reading the owning shard.
    pub fn read_and_dequantize_tensor(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let element_count = tensor_ref.info.element_count();
        let raw = self.read_tensor_bytes(name)?;
        dequantize(tensor_ref.info.ggml_type, &raw, element_count)
    }

    /// Reads one row's raw bytes out of a 2D `[row_len, num_rows]` tensor —
    /// the llama.cpp/GGUF convention `token_embd.weight`/`output.weight` use,
    /// with `ne[0]` the contiguous embedding row and `ne[1]` the vocabulary
    /// id as the slow-varying index — touching only that row's span, never
    /// the whole tensor.
    ///
    /// `bytes_per_row` is derived by dividing [`tensor_byte_span`] by
    /// `num_rows`, so it is exact only when the tensor's total byte length
    /// carries no inter-tensor alignment padding. Every block-quantized
    /// format this crate supports has a per-block byte size that is already
    /// a multiple of GGUF's default 32-byte alignment, and `row_len` here
    /// (`hidden_dim`, always a multiple of the block size) makes each row —
    /// and the whole tensor — land on an aligned boundary with no padding
    /// gap. A row length that is *not* block/alignment-aligned would corrupt
    /// this division silently; there is no runtime check for it.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::TensorNotFound` if `name` isn't indexed,
    /// `GgufError::NotMatrixShaped` if `tensor.shape` isn't 2D,
    /// `GgufError::RowIndexOutOfRange` if `row_index >= num_rows`, or an I/O
    /// error from reading the owning shard.
    pub fn read_tensor_row_bytes(
        &self,
        name: &str,
        row_index: usize,
    ) -> Result<Vec<u8>, GgufError> {
        self.read_tensor_row_range_bytes(name, row_index, 1)
    }

    /// [`Self::read_tensor_row_bytes`] over `num_rows` *contiguous* rows in
    /// one positioned read.
    ///
    /// Rows of a `[row_len, num_rows]` GGUF matrix are adjacent in the file,
    /// so a range costs one seek and one read instead of `num_rows` of each.
    /// That is what makes a full output projection affordable without ever
    /// materializing the whole matrix: walk the vocabulary in chunks,
    /// dequantizing one chunk at a time.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::TensorNotFound` if `name` isn't indexed,
    /// `GgufError::NotMatrixShaped` if `tensor.shape` isn't 2D,
    /// `GgufError::RowIndexOutOfRange` if the range runs past the last row,
    /// or an I/O error from reading the owning shard.
    pub fn read_tensor_row_range_bytes(
        &self,
        name: &str,
        start_row: usize,
        num_rows_wanted: usize,
    ) -> Result<Vec<u8>, GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let info = tensor_ref.info;
        let [_row_len, num_rows] = info.shape[..] else {
            return Err(GgufError::NotMatrixShaped(info.shape.clone()));
        };
        // The *last* row touched must exist; an empty range is rejected as a
        // caller bug rather than silently returning no bytes.
        let last = (start_row as u64)
            .saturating_add(num_rows_wanted as u64)
            .saturating_sub(1);
        if num_rows_wanted == 0 || last >= num_rows {
            // Report the offending row, not the exclusive end, so a
            // single-row read still names the index the caller asked for.
            return Err(GgufError::RowIndexOutOfRange {
                index: usize::try_from(last).unwrap_or(start_row),
                num_rows,
            });
        }

        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let total_span = tensor_byte_span(shard, info, total_file_len);
        let bytes_per_row = total_span / num_rows;
        let row_byte_offset = u64::try_from(start_row)
            .unwrap_or(0)
            .saturating_mul(bytes_per_row);
        let abs_offset = shard
            .data_section_offset
            .saturating_add(info.offset)
            .saturating_add(row_byte_offset);

        let span = bytes_per_row.saturating_mul(num_rows_wanted as u64);
        let alloc_len = checked_alloc_len(span, total_file_len)?;
        let mut reader = self.reader(tensor_ref.shard_index)?;
        reader.seek(SeekFrom::Start(abs_offset))?;
        let mut buf = vec![0u8; alloc_len];
        reader.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// [`Self::read_tensor_row_bytes`], dequantized to `f32`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_tensor_row_bytes`], plus
    /// `GgufError::UnsupportedDequant` if no dequant function exists yet for
    /// the tensor's type.
    pub fn read_and_dequantize_matrix_row(
        &self,
        name: &str,
        row_index: usize,
    ) -> Result<Vec<f32>, GgufError> {
        self.read_and_dequantize_row_range(name, row_index, 1)
    }

    /// [`Self::read_tensor_row_range_bytes`], dequantized to `f32` —
    /// `num_rows_wanted * row_len` values, row-major.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_tensor_row_range_bytes`], plus
    /// `GgufError::UnsupportedDequant` for a type with no dequant function.
    pub fn read_and_dequantize_row_range(
        &self,
        name: &str,
        start_row: usize,
        num_rows_wanted: usize,
    ) -> Result<Vec<f32>, GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let row_len = tensor_ref.info.shape[0];
        let ggml_type = tensor_ref.info.ggml_type;
        let raw = self.read_tensor_row_range_bytes(name, start_row, num_rows_wanted)?;
        dequantize(
            ggml_type,
            &raw,
            row_len.saturating_mul(num_rows_wanted as u64),
        )
    }

    /// One expert's slice of a 3D `[in_dim, out_dim, num_experts]` tensor,
    /// dequantized — the split-set counterpart of
    /// [`crate::read_and_dequantize_expert_slice`], with the same addressing.
    ///
    /// Used for both the routed `ffn_*_exps` tensors and the resident
    /// `ffn_*_shexp` ones: they share the expert-packed layout, they differ
    /// only in how often a slice is needed.
    ///
    /// # Errors
    ///
    /// Returns `GgufError::TensorNotFound` if `name` isn't indexed,
    /// `GgufError::NotExpertPacked` if its shape isn't 3D,
    /// `GgufError::ExpertIndexOutOfRange`, `GgufError::UnsupportedDequant`,
    /// or an I/O error from reading the owning shard.
    pub fn read_and_dequantize_expert_slice(
        &self,
        name: &str,
        expert_index: usize,
    ) -> Result<Vec<f32>, GgufError> {
        let tensor_ref = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let info = tensor_ref.info;
        let ggml_type = info.ggml_type;
        let total_file_len = self.file_lens[tensor_ref.shard_index];
        let shard = &self.shards[tensor_ref.shard_index];
        let mut reader = self.reader(tensor_ref.shard_index)?;
        let (raw, elements) =
            crate::read_expert_slice_raw(&mut reader, shard, info, expert_index, total_file_len)?;
        dequantize(ggml_type, &raw, elements)
    }
}

/// Drops any trailing alignment padding from `raw`, leaving exactly the
/// bytes `elements` values occupy in `ggml_type`'s layout. A no-op when the
/// type has no known packed length, or when `raw` is already that short —
/// truncation only ever removes padding, never data.
/// The exact packed byte length of `elements` in `ggml_type`, or `span`
/// when the type has no known layout. Never larger than `span`: the span
/// includes GGUF's inter-tensor alignment padding, the packed length does
/// not.
fn packed_or_span(ggml_type: crate::GgmlType, elements: u64, span: u64) -> u64 {
    crate::quantized_byte_len(ggml_type, elements).map_or(span, |packed| packed.min(span))
}

fn trim_to_packed_len(raw: &mut Vec<u8>, ggml_type: crate::GgmlType, elements: u64) {
    if let Some(packed) = crate::quantized_byte_len(ggml_type, elements)
        && let Ok(packed) = usize::try_from(packed)
        && packed < raw.len()
    {
        raw.truncate(packed);
    }
}

/// Parsed pieces of a `*-NNNNN-of-MMMMM.gguf` filename.
struct SplitFilenameInfo {
    /// Everything before the `-NNNNN-of-MMMMM.gguf` suffix.
    prefix: String,
    /// Total shard count, from the `MMMMM` field.
    total: u32,
    /// Zero-padded digit width shared by `NNNNN` and `MMMMM`.
    digits: usize,
}

fn parse_split_filename(path: &Path) -> Option<SplitFilenameInfo> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, index_str) = before_of.rsplit_once('-')?;
    if index_str.is_empty()
        || total_str.is_empty()
        || !index_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let total: u32 = total_str.parse().ok()?;
    Some(SplitFilenameInfo {
        prefix: prefix.to_string(),
        total,
        digits: total_str.len(),
    })
}

/// Discovers every sibling shard path implied by `first_shard`'s filename,
/// without opening or reading any of them.
fn discover_sibling_paths(first_shard: &Path) -> Result<Vec<PathBuf>, GgufError> {
    let info = parse_split_filename(first_shard)
        .ok_or_else(|| GgufError::SplitFilenamePattern(first_shard.to_path_buf()))?;
    let dir = first_shard.parent().unwrap_or_else(|| Path::new("."));

    let mut paths = Vec::with_capacity(info.total as usize);
    for i in 1..=info.total {
        let name = format!(
            "{}-{:0width$}-of-{:0width$}.gguf",
            info.prefix,
            i,
            info.total,
            width = info.digits
        );
        let path = dir.join(name);
        if !path.exists() {
            return Err(GgufError::SplitSiblingMissing(path));
        }
        paths.push(path);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgmlType;
    use crate::writer::GgufWriter;

    /// A fresh, uniquely-named temp directory for one test's synthetic
    /// shards. Not cleaned up afterwards (test dirs are tiny — a handful of
    /// KB — and left for inspection on failure), but each test gets its own
    /// directory so parallel runs never collide.
    fn temp_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "inkwell-gguf-split-test-{tag}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(path: &Path, w: &GgufWriter) {
        let mut bytes = Vec::new();
        w.write_to(&mut bytes).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn two_shard_set_indexes_all_tensors_and_merges_metadata() {
        let dir = temp_dir("two-shard");

        let mut w1 = GgufWriter::new();
        w1.metadata("general.name", GgufValue::String("tiny".into()))
            .metadata("split.count", GgufValue::U32(2))
            .metadata("split.tensors.count", GgufValue::U32(2));
        let shard1 = dir.join("model-00001-of-00002.gguf");
        write_shard(&shard1, &w1);

        let mut w2 = GgufWriter::new();
        w2.metadata("split.count", GgufValue::U32(2))
            .metadata("split.tensors.count", GgufValue::U32(2))
            .tensor_f32("a.weight", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .tensor_f32("b.weight", vec![3], vec![5.0, 6.0, 7.0]);
        let shard2 = dir.join("model-00002-of-00002.gguf");
        write_shard(&shard2, &w2);

        let split = GgufSplit::open(&shard1).expect("split set should open");
        assert_eq!(split.tensor_count(), 2);
        assert_eq!(split.metadata_str("general.name"), Some("tiny"));

        let a = split.tensor("a.weight").expect("a.weight indexed");
        assert_eq!(a.shard_index, 1);
        assert_eq!(a.info.shape, vec![2, 2]);

        // `read_tensor_bytes` derives the span from file layout, like
        // `read_tensor_raw_span` (see its docs): for the last tensor in a
        // shard that includes trailing alignment padding, so only the first
        // 3 elements (the tensor's own 12 bytes) are meaningful here.
        let bytes = split.read_tensor_bytes("b.weight").expect("read b.weight");
        let values: Vec<f32> = bytes[..12]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, vec![5.0, 6.0, 7.0]);
    }

    #[test]
    fn metadata_only_first_shard_has_zero_tensors() {
        let dir = temp_dir("metadata-only-first");

        let mut w1 = GgufWriter::new();
        w1.metadata("general.name", GgufValue::String("tiny".into()))
            .metadata("split.count", GgufValue::U32(2))
            .metadata("split.tensors.count", GgufValue::U32(1));
        let shard1 = dir.join("model-00001-of-00002.gguf");
        write_shard(&shard1, &w1);

        let mut w2 = GgufWriter::new();
        w2.metadata("split.count", GgufValue::U32(2))
            .metadata("split.tensors.count", GgufValue::U32(1))
            .tensor_f32("only.weight", vec![4], vec![1.0, 2.0, 3.0, 4.0]);
        let shard2 = dir.join("model-00002-of-00002.gguf");
        write_shard(&shard2, &w2);

        let split = GgufSplit::open(&shard1).expect("split set should open");
        assert_eq!(split.tensor_count(), 1);
        assert_eq!(split.metadata_str("general.name"), Some("tiny"));
        assert!(split.tensor("only.weight").is_some());
    }

    #[test]
    fn duplicate_tensor_name_across_shards_is_rejected() {
        let dir = temp_dir("duplicate-name");

        let mut w1 = GgufWriter::new();
        w1.tensor_f32("dup.weight", vec![2], vec![1.0, 2.0]);
        let shard1 = dir.join("s1.gguf");
        write_shard(&shard1, &w1);

        let mut w2 = GgufWriter::new();
        w2.tensor_f32("dup.weight", vec![2], vec![3.0, 4.0]);
        let shard2 = dir.join("s2.gguf");
        write_shard(&shard2, &w2);

        let err = GgufSplit::open_shards(vec![shard1, shard2]).unwrap_err();
        assert!(matches!(err, GgufError::DuplicateTensorName(name) if name == "dup.weight"));
    }

    #[test]
    fn tensor_count_mismatch_against_split_tensors_count_is_rejected() {
        let dir = temp_dir("count-mismatch");

        let mut w1 = GgufWriter::new();
        w1.metadata("split.tensors.count", GgufValue::U32(5)) // wrong: only 1 tensor actually exists
            .tensor_f32("only.weight", vec![2], vec![1.0, 2.0]);
        let shard1 = dir.join("s1.gguf");
        write_shard(&shard1, &w1);

        let err = GgufSplit::open_shards(vec![shard1]).unwrap_err();
        assert!(matches!(
            err,
            GgufError::SplitTensorCountMismatch {
                declared: 5,
                found: 1
            }
        ));
    }

    #[test]
    fn shard_count_mismatch_against_split_count_is_rejected() {
        let dir = temp_dir("shard-count-mismatch");

        let mut w1 = GgufWriter::new();
        w1.metadata("split.count", GgufValue::U32(3)); // wrong: only 1 shard actually opened
        let shard1 = dir.join("s1.gguf");
        write_shard(&shard1, &w1);

        let err = GgufSplit::open_shards(vec![shard1]).unwrap_err();
        assert!(matches!(
            err,
            GgufError::SplitCountMismatch {
                declared: 3,
                found: 1
            }
        ));
    }

    #[test]
    fn missing_sibling_shard_is_rejected_before_any_read() {
        let dir = temp_dir("missing-sibling");

        let mut w1 = GgufWriter::new();
        w1.metadata("general.name", GgufValue::String("tiny".into()));
        // Filename claims a 3-shard set, but shard 2 and 3 are never written.
        let shard1 = dir.join("model-00001-of-00003.gguf");
        write_shard(&shard1, &w1);

        let err = GgufSplit::open(&shard1).unwrap_err();
        assert!(matches!(err, GgufError::SplitSiblingMissing(_)));
    }

    #[test]
    fn open_rejects_filename_not_matching_split_convention() {
        let dir = temp_dir("bad-filename");
        let mut w1 = GgufWriter::new();
        w1.metadata("general.name", GgufValue::String("tiny".into()));
        let path = dir.join("not-a-split-name.gguf");
        write_shard(&path, &w1);

        let err = GgufSplit::open(&path).unwrap_err();
        assert!(matches!(err, GgufError::SplitFilenamePattern(_)));
    }

    #[test]
    fn read_and_dequantize_tensor_matches_read_tensor_bytes() {
        let dir = temp_dir("dequant-whole-tensor");
        let mut w = GgufWriter::new();
        w.metadata("split.count", GgufValue::U32(1))
            .metadata("split.tensors.count", GgufValue::U32(1))
            .tensor_f32("a.weight", vec![2, 2], vec![1.0, -2.0, 3.5, 4.0]);
        let shard = dir.join("model-00001-of-00001.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open(&shard).expect("open");
        let values = split
            .read_and_dequantize_tensor("a.weight")
            .expect("dequantize a.weight");
        assert_eq!(values, vec![1.0, -2.0, 3.5, 4.0]);
    }

    /// The direct-into-`GpuBytes` reads must return byte-for-byte what the
    /// `Vec<u8>` ones do — same span, same packed trim — for both a whole
    /// tensor and one expert slice. The only difference is that no
    /// intermediate `Vec` exists, which is the point: the two-step form
    /// doubles a large tensor's transient footprint.
    #[test]
    fn gpu_bytes_reads_match_the_vec_reads_exactly() {
        let dir = temp_dir("gpu-bytes-reads");
        let mut w = GgufWriter::new();
        // `[in_dim, out_dim, num_experts]`, the expert-packed convention.
        let experts: Vec<f32> = (0..24i16).map(|i| f32::from(i) * 0.25 - 3.0).collect();
        w.metadata("split.count", GgufValue::U32(1))
            .metadata("split.tensors.count", GgufValue::U32(2))
            .tensor_f32("a.weight", vec![4, 2], (0..8i16).map(f32::from).collect())
            .tensor_f32("e.weight", vec![4, 2, 3], experts);
        let shard = dir.join("model-00001-of-00001.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open(&shard).expect("open");

        let (want, want_elements) = split
            .read_tensor_bytes_packed("a.weight")
            .expect("packed vec read");
        let (got, got_elements) = split
            .read_tensor_gpu_bytes("a.weight")
            .expect("packed gpu-bytes read");
        assert_eq!(got_elements, want_elements);
        assert_eq!(got.as_slice(), want.as_slice());

        for expert in 0..3 {
            let (want, want_elements) = split
                .read_expert_slice_bytes("e.weight", expert)
                .expect("expert vec read");
            let (got, got_elements) = split
                .read_expert_slice_gpu_bytes("e.weight", expert)
                .expect("expert gpu-bytes read");
            assert_eq!(got_elements, want_elements, "expert {expert} element count");
            assert_eq!(got.as_slice(), want.as_slice(), "expert {expert} bytes");
        }
    }

    #[test]
    fn read_and_dequantize_tensor_rejects_unknown_name() {
        let dir = temp_dir("dequant-unknown");
        let mut w = GgufWriter::new();
        w.tensor_f32("a.weight", vec![2], vec![1.0, 2.0]);
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");
        let err = split
            .read_and_dequantize_tensor("missing.weight")
            .unwrap_err();
        assert!(matches!(err, GgufError::TensorNotFound(name) if name == "missing.weight"));
    }

    /// A 2D `[row_len, num_rows]` tensor, laid out exactly like
    /// `token_embd.weight`: contiguous rows, one per outer index. Verifies
    /// `read_and_dequantize_matrix_row` fetches only the requested row and
    /// gets the right values, without touching the rest of the tensor.
    ///
    /// Row length (8 f32 = 32 bytes) is a multiple of the default 32-byte
    /// GGUF alignment, matching how a real quantized row (block sizes are
    /// themselves 32-byte multiples) never picks up an inter-tensor
    /// alignment gap that `tensor_byte_span` would fold into the row math.
    /// A trailing tensor follows so `embd.weight` is not last in the shard.
    /// `[start, end)` as `f32`s — every value here is a small integer, so
    /// the widening through `u8` is exact, just spelled to keep clippy's
    /// `cast_precision_loss` lint happy about a direct `i as f32`.
    fn f32_seq(start: u8, end: u8) -> Vec<f32> {
        (start..end).map(f32::from).collect()
    }

    #[test]
    fn matrix_row_lookup_reads_only_the_requested_row() {
        let dir = temp_dir("matrix-row");
        let mut w = GgufWriter::new();
        // row_len=8, num_rows=4: row i is [i*8 .. i*8+8).
        let data = f32_seq(0, 32);
        w.tensor_f32("embd.weight", vec![8, 4], data).tensor_f32(
            "trailing.weight",
            vec![1],
            vec![99.0],
        );
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");

        let row0 = split
            .read_and_dequantize_matrix_row("embd.weight", 0)
            .expect("row 0");
        assert_eq!(row0, f32_seq(0, 8));

        let row2 = split
            .read_and_dequantize_matrix_row("embd.weight", 2)
            .expect("row 2");
        assert_eq!(row2, f32_seq(16, 24));

        let row3 = split
            .read_and_dequantize_matrix_row("embd.weight", 3)
            .expect("last row");
        assert_eq!(row3, f32_seq(24, 32));
    }

    #[test]
    fn matrix_row_lookup_rejects_out_of_range_index() {
        let dir = temp_dir("matrix-row-oob");
        let mut w = GgufWriter::new();
        w.tensor_f32("embd.weight", vec![2, 3], vec![0.0; 6]);
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");
        let err = split
            .read_and_dequantize_matrix_row("embd.weight", 3)
            .unwrap_err();
        assert!(matches!(
            err,
            GgufError::RowIndexOutOfRange {
                index: 3,
                num_rows: 3
            }
        ));
    }

    /// A row *range* must return exactly the concatenated rows, in order,
    /// and must not run past the end of the tensor into whatever is stored
    /// after it — the failure mode that would silently corrupt a chunked
    /// output projection.
    #[test]
    fn row_range_reads_contiguous_rows_and_stops_at_the_end() {
        let dir = temp_dir("row-range");
        let mut w = GgufWriter::new();
        let data = f32_seq(0, 32);
        w.tensor_f32("embd.weight", vec![8, 4], data).tensor_f32(
            "trailing.weight",
            vec![1],
            vec![99.0],
        );
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");

        let first_two = split
            .read_and_dequantize_row_range("embd.weight", 0, 2)
            .expect("rows 0..2");
        assert_eq!(first_two, f32_seq(0, 16));

        let last_two = split
            .read_and_dequantize_row_range("embd.weight", 2, 2)
            .expect("rows 2..4");
        assert_eq!(last_two, f32_seq(16, 32));

        // Walking the whole tensor in chunks must reconstruct it exactly.
        let mut walked = Vec::new();
        for start in (0..4).step_by(3) {
            let n = 3.min(4 - start);
            walked.extend(
                split
                    .read_and_dequantize_row_range("embd.weight", start, n)
                    .expect("chunk"),
            );
        }
        assert_eq!(walked, f32_seq(0, 32));

        // One row past the end, and a zero-length range, are both errors.
        assert!(matches!(
            split.read_and_dequantize_row_range("embd.weight", 3, 2),
            Err(GgufError::RowIndexOutOfRange {
                index: 4,
                num_rows: 4
            })
        ));
        assert!(matches!(
            split.read_and_dequantize_row_range("embd.weight", 0, 0),
            Err(GgufError::RowIndexOutOfRange { .. })
        ));
    }

    /// The split-set expert-slice reader must address the same bytes as the
    /// single-file `read_and_dequantize_expert_slice`.
    #[test]
    fn expert_slice_reads_one_slice_of_a_3d_tensor() {
        let dir = temp_dir("expert-slice");
        let mut w = GgufWriter::new();
        // [in_dim=8, out_dim=1, num_experts=2]: expert e is [e*8 .. e*8+8).
        //
        // 64 bytes total, an exact multiple of GGUF's 32-byte alignment, on
        // purpose. `tensor_byte_span` measures to the *next* tensor's
        // offset (or EOF), so any alignment padding after this tensor is
        // included in the span and divided among the experts — a tensor
        // whose byte size is not a multiple of `alignment * num_experts`
        // would have every slice after the first shifted. Real expert
        // tensors are multiples of 32 with 256 experts, so this never bites
        // there; it is documented here rather than discovered later.
        w.tensor_f32("blk.0.ffn_gate_exps.weight", vec![8, 1, 2], f32_seq(0, 16));
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");
        assert_eq!(
            split
                .read_and_dequantize_expert_slice("blk.0.ffn_gate_exps.weight", 0)
                .expect("expert 0"),
            f32_seq(0, 8)
        );
        assert_eq!(
            split
                .read_and_dequantize_expert_slice("blk.0.ffn_gate_exps.weight", 1)
                .expect("expert 1"),
            f32_seq(8, 16)
        );
        assert!(matches!(
            split.read_and_dequantize_expert_slice("blk.0.ffn_gate_exps.weight", 2),
            Err(GgufError::ExpertIndexOutOfRange {
                index: 2,
                num_experts: 2
            })
        ));
    }

    #[test]
    fn matrix_row_lookup_rejects_non_2d_tensor() {
        let dir = temp_dir("matrix-row-not-2d");
        let mut w = GgufWriter::new();
        w.tensor_f32("v.weight", vec![4], vec![1.0, 2.0, 3.0, 4.0]);
        let shard = dir.join("s.gguf");
        write_shard(&shard, &w);

        let split = GgufSplit::open_shards(vec![shard]).expect("open");
        let err = split
            .read_and_dequantize_matrix_row("v.weight", 0)
            .unwrap_err();
        assert!(matches!(err, GgufError::NotMatrixShaped(shape) if shape == vec![4]));
    }

    /// Requires the real Inkling-Small UD-IQ1_S split under `models/`
    /// (13 MB / 49.66 GB / 25.09 GB, gitignored — see
    /// `scripts/fetch-inkling.sh`).
    ///
    /// *** MACHINE SAFETY ***: this test never reads a shard whole and never
    /// allocates a shard-sized buffer. `GgufSplit::open` parses only the
    /// header/metadata/tensor-info region of each shard (bytes, not
    /// gigabytes — [`GgufFile::parse`] stops reading once tensor info ends).
    /// The only tensor *data* this test reads is `blk.0.attn_q_norm.weight`
    /// (128 f32 = 512 bytes). It deliberately never calls
    /// `read_tensor_bytes` on `token_embd.weight` (~463 MB) or any
    /// `*_exps` tensor (multi-GB) — those are only inspected via `tensor()`,
    /// which reads nothing.
    #[test]
    #[ignore = "requires the real Inkling-Small UD-IQ1_S split under models/"]
    fn opens_the_real_inkling_split_and_resolves_known_tensors() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/UD-IQ1_S");
        let shard1 = dir.join("Inkling-Small-UD-IQ1_S-00001-of-00003.gguf");
        if !shard1.exists() {
            eprintln!("skipping: {shard1:?} not present");
            return;
        }

        let split = GgufSplit::open(&shard1).expect("open the real split set");

        assert_eq!(split.tensor_count(), 960, "split.tensors.count is 960");
        assert_eq!(
            split.metadata_u64("inkling.block_count"),
            Some(42),
            "metadata must come through even though shard 1 has zero tensors"
        );

        // token_embd.weight: resident block, Q4_K, lives in shard 2 (index 1).
        // Shape/type only — never read its ~463 MB of tensor data.
        let token_embd = split
            .tensor("token_embd.weight")
            .expect("token_embd.weight indexed");
        assert_eq!(token_embd.shard_index, 1);
        assert_eq!(token_embd.info.shape, vec![4096, 201_024]);
        assert_eq!(token_embd.info.ggml_type, GgmlType::Q4K);

        // A layer-41 tensor lives in shard 3 (index 2), proving the index
        // spans all shards, not just the first with tensors.
        let last_layer = split
            .tensor("blk.41.attn_norm.weight")
            .expect("blk.41.attn_norm.weight indexed");
        assert_eq!(last_layer.shard_index, 2);
        assert_eq!(last_layer.info.shape, vec![4096]);

        // A multi-GB expert tensor: shape/type check only, no data read.
        let expert_tensor = split
            .tensor("blk.41.ffn_gate_exps.weight")
            .expect("blk.41.ffn_gate_exps.weight indexed");
        assert_eq!(expert_tensor.shard_index, 2);
        assert_eq!(expert_tensor.info.shape, vec![4096, 2048, 256]);

        // The one real data read this test performs: 512 bytes.
        let small = split
            .tensor("blk.0.attn_q_norm.weight")
            .expect("blk.0.attn_q_norm.weight indexed");
        assert_eq!(small.info.shape, vec![128]);
        assert_eq!(small.info.ggml_type, GgmlType::F32);

        let bytes = split
            .read_tensor_bytes("blk.0.attn_q_norm.weight")
            .expect("read the small tensor's bytes");
        assert_eq!(bytes.len(), 512, "128 f32 = 512 bytes");
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(
            values.iter().all(|v| v.is_finite()),
            "no NaN/Inf in real weights"
        );
        assert!(
            values.iter().any(|&v| v != 0.0),
            "a real trained norm tensor shouldn't decode to all zeros"
        );
    }
}
