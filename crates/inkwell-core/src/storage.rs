//! Wiring to `skeg-hull` (on-disk section checksums) and `skeg-platform`
//! (cache-bypassing file I/O).

use std::io;
use std::path::Path;

use inkwell_gguf::{GgufFile, TensorInfo, tensor_byte_span};
use skeg_platform::file::PlatformFile;

/// A model weight file opened with the platform's cache-bypass flags
/// (`F_NOCACHE` on macOS) applied, so reads do not go through the OS page
/// cache.
pub struct WeightSource {
    file: PlatformFile,
}

impl WeightSource {
    /// # Errors
    ///
    /// Returns an I/O error if `path` doesn't exist or the platform's
    /// cache-bypass flags can't be applied.
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: PlatformFile::open(path)?,
        })
    }

    /// # Errors
    ///
    /// Returns an I/O error if the file's metadata can't be read.
    pub fn size(&self) -> io::Result<u64> {
        self.file.size()
    }

    /// Reads `tensor`'s raw bytes.
    ///
    /// Spans are measured with `tensor_byte_span`, not
    /// `TensorInfo::simple_byte_len`, so block-quantized tensors read
    /// correctly.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the read is short or otherwise fails.
    pub fn read_tensor_span(&self, file: &GgufFile, tensor: &TensorInfo) -> io::Result<Vec<u8>> {
        let total_len = self.size()?;
        let span = tensor_byte_span(file, tensor, total_len);
        let abs_offset = file.data_section_offset + tensor.offset;
        let mut buf = vec![0u8; usize::try_from(span).unwrap_or(usize::MAX)];
        let n = self.file.pread_sync(abs_offset, &mut buf)?;
        if (n as u64) < span {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short read for {}: got {n}, wanted {span}", tensor.name),
            ));
        }
        Ok(buf)
    }
}

/// Verifies a section's payload against a recorded CRC32C.
#[must_use]
pub fn verify_section_checksum(payload: &[u8], expected: u32) -> bool {
    skeg_hull::checksum::crc32c(payload) == expected
}
