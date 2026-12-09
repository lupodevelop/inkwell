//! Page-aligned, shareable byte storage for streamed model weights.
//!
//! Buffers are page-aligned and page-sized so they can be registered with a
//! GPU backend without copying. [`GpuBytes`] has two backings: an owned
//! allocation (optionally recycled through [`GpuBytesPool`]) and, on Unix, a
//! read-only `mmap` of a whole file via [`GpuBytes::map_readonly`]. The pool
//! reuses host allocations only; GPU registrations stay owned by the backend.
//!
//! [`GpuByteSpan`] carries an explicit `(storage, offset, len)` view, because
//! one mapping covers a whole file while individual tensors start at
//! arbitrary, not necessarily page-aligned, offsets inside it.
//!
//! # Safety
//!
//! [`GpuBytes::map_readonly`], its `Drop` path, and [`GpuByteSpan::as_slice`]
//! are the only `unsafe` code in this crate: `libc::mmap`/`libc::munmap` FFI
//! and one slice built from a validated raw pointer and length.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::io::{self, Read};
use std::sync::{Arc, Mutex};

use skeg_platform::aligned::AlignedBytes;

fn page_size() -> usize {
    page_size::get()
}

fn round_up_to_page(len: usize) -> usize {
    let page = page_size();
    len.div_ceil(page) * page
}

struct PoolState {
    free: HashMap<usize, Vec<AlignedBytes>>,
    free_bytes: usize,
}

struct PoolInner {
    state: Mutex<PoolState>,
    budget_bytes: usize,
}

/// Bounded pool of page-aligned allocations keyed by padded byte length.
#[derive(Clone)]
pub struct GpuBytesPool {
    inner: Arc<PoolInner>,
}

impl GpuBytesPool {
    /// Creates a pool with a maximum amount of retained free storage.
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                state: Mutex::new(PoolState {
                    free: HashMap::new(),
                    free_bytes: 0,
                }),
                budget_bytes,
            }),
        }
    }

    /// Bytes currently retained for reuse, excluding live allocations.
    ///
    /// # Panics
    ///
    /// Panics if the pool mutex was poisoned by a previous panic.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.inner
            .state
            .lock()
            .expect("byte pool mutex poisoned")
            .free_bytes
    }

    /// Takes a page-aligned allocation, reusing an exact-size free block when
    /// possible.
    fn take(&self, padded_len: usize) -> AlignedBytes {
        let mut state = self.inner.state.lock().expect("byte pool mutex poisoned");
        let block = state.free.get_mut(&padded_len).and_then(Vec::pop);
        if let Some(block) = block {
            state.free_bytes -= padded_len;
            if state.free.get(&padded_len).is_some_and(Vec::is_empty) {
                state.free.remove(&padded_len);
            }
            return block;
        }
        AlignedBytes::alloc(padded_len, page_size())
    }

    fn put(&self, block: AlignedBytes) {
        let padded_len = block.len();
        let mut state = self.inner.state.lock().expect("byte pool mutex poisoned");
        if state.free_bytes + padded_len <= self.inner.budget_bytes {
            state.free.entry(padded_len).or_default().push(block);
            state.free_bytes += padded_len;
        }
    }
}

impl Default for GpuBytesPool {
    fn default() -> Self {
        Self::new(256 * 1024 * 1024)
    }
}

/// A read-only `mmap`ed region backing a [`GpuBytes`]. Exactly one of
/// `GpuBytes::buf` and `GpuBytes::mapped` is `Some`.
#[cfg(unix)]
struct MappedRegion {
    ptr: std::ptr::NonNull<u8>,
    /// The file's real byte length, NOT rounded to a page boundary:
    /// `munmap` must be called with the same length `mmap` was given.
    len: usize,
}

// SAFETY: `MappedRegion` only ever exposes read-only access to the mapped
// bytes (via `GpuBytes::as_slice`/`as_ptr`, both `&self`); nothing mutates
// through this pointer, so sharing it across threads is the same guarantee
// a `&[u8]` already gives.
#[cfg(unix)]
unsafe impl Send for MappedRegion {}
#[cfg(unix)]
unsafe impl Sync for MappedRegion {}

/// Uninhabited stand-in on non-Unix so `Option<MappedRegion>` stays a valid
/// field without `#[cfg(unix)]` on every struct literal.
#[cfg(not(unix))]
enum MappedRegion {}

/// Page-aligned byte storage with a separate logical length from its padded
/// allocation length. Cloning is intentionally not implemented; callers
/// should share it with `Arc<GpuBytes>`.
pub struct GpuBytes {
    buf: Option<AlignedBytes>,
    mapped: Option<MappedRegion>,
    real_len: usize,
    pool: Option<Arc<PoolInner>>,
}

/// Advises the kernel to prefetch `len` bytes at `offset` of `file` into the
/// page cache, ahead of the read that will consume them (macOS
/// `fcntl(F_RDADVISE)`).
///
/// Best-effort: any failure, or a non-macOS build, is a silent no-op.
pub fn advise_readahead(file: &std::fs::File, offset: u64, len: u64) {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        let Ok(ra_offset) = libc::off_t::try_from(offset) else {
            return;
        };
        let Ok(ra_count) = libc::c_int::try_from(len) else {
            return;
        };
        let advisory = libc::radvisory {
            ra_offset,
            ra_count,
        };
        // SAFETY: plain fcntl on an owned, open fd with a stack-allocated
        // advisory struct — no memory handed to the kernel outlives the call.
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &advisory);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (file, offset, len);
    }
}

impl std::fmt::Debug for GpuBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Not derived: printing megabytes of weight bytes is never useful.
        f.debug_struct("GpuBytes")
            .field("len", &self.real_len)
            .field("mapped", &self.mapped.is_some())
            .field("pooled", &self.pool.is_some())
            .finish_non_exhaustive()
    }
}

impl GpuBytes {
    /// Copies `data` into a fresh page-aligned allocation.
    ///
    /// # Panics
    ///
    /// Panics if `data` is empty or the allocator cannot provide storage.
    #[must_use]
    pub fn from_slice(data: &[u8]) -> Self {
        assert!(
            !data.is_empty(),
            "GpuBytes::from_slice: data must not be empty"
        );
        Self::from_allocation(
            AlignedBytes::alloc(round_up_to_page(data.len()), page_size()),
            data,
        )
    }

    /// Copies `data` into a pooled page-aligned allocation.
    ///
    /// # Panics
    ///
    /// Panics if `data` is empty, the pool mutex was poisoned, or the
    /// allocator cannot provide storage.
    #[must_use]
    pub fn from_slice_in(pool: &GpuBytesPool, data: &[u8]) -> Self {
        assert!(
            !data.is_empty(),
            "GpuBytes::from_slice_in: data must not be empty"
        );
        let padded_len = round_up_to_page(data.len());
        let mut buf = pool.take(padded_len);
        buf.as_mut_slice()[..data.len()].copy_from_slice(data);
        Self {
            buf: Some(buf),
            mapped: None,
            real_len: data.len(),
            pool: Some(Arc::clone(&pool.inner)),
        }
    }

    /// Reads directly into a pooled page-aligned allocation.
    ///
    /// # Errors
    ///
    /// Returns the reader's error without exposing a partially-filled buffer.
    ///
    /// # Panics
    ///
    /// Panics if `real_len` is zero, the pool mutex was poisoned, or the
    /// allocator cannot provide storage.
    pub fn from_reader_in<R: Read>(
        pool: &GpuBytesPool,
        reader: &mut R,
        real_len: usize,
    ) -> io::Result<Self> {
        assert!(
            real_len > 0,
            "GpuBytes::from_reader_in: length must not be zero"
        );
        let padded_len = round_up_to_page(real_len);
        let mut buf = pool.take(padded_len);
        if let Err(error) = reader.read_exact(&mut buf.as_mut_slice()[..real_len]) {
            pool.put(buf);
            return Err(error);
        }
        Ok(Self {
            buf: Some(buf),
            mapped: None,
            real_len,
            pool: Some(Arc::clone(&pool.inner)),
        })
    }

    /// Reads `real_len` bytes straight into a fresh page-aligned
    /// allocation, with no intermediate `Vec<u8>`.
    ///
    /// [`Self::from_slice`] doubles a large tensor's transient footprint:
    /// the caller's `Vec` and this allocation are both live across the copy,
    /// which for Inkling's 463 MB `output.weight` is ~926 MB of peak that
    /// nothing accounts for. This is the unpooled sibling of
    /// [`Self::from_reader_in`], for a caller that wants the direct read
    /// without a pool's retained bytes.
    ///
    /// # Errors
    ///
    /// Returns the reader's error without exposing a partially-filled
    /// buffer.
    ///
    /// # Panics
    ///
    /// Panics if `real_len` is zero or the allocator cannot provide storage.
    pub fn from_reader<R: Read>(reader: &mut R, real_len: usize) -> io::Result<Self> {
        assert!(
            real_len > 0,
            "GpuBytes::from_reader: length must not be zero"
        );
        let mut buf = AlignedBytes::alloc(round_up_to_page(real_len), page_size());
        reader.read_exact(&mut buf.as_mut_slice()[..real_len])?;
        Ok(Self {
            buf: Some(buf),
            mapped: None,
            real_len,
            pool: None,
        })
    }

    fn from_allocation(mut buf: AlignedBytes, data: &[u8]) -> Self {
        buf.as_mut_slice()[..data.len()].copy_from_slice(data);
        Self {
            buf: Some(buf),
            mapped: None,
            real_len: data.len(),
            pool: None,
        }
    }

    /// Memory-maps the whole of `path` read-only: the zero-copy alternative
    /// to [`Self::from_reader_in`]. The mapping is page-aligned by
    /// construction. Returns an `Arc` because one mapping is normally shared
    /// across many [`GpuByteSpan`]s, one per tensor in the file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the file can't be opened or stat'd, is empty,
    /// its length overflows `usize`, or `mmap` fails.
    ///
    /// # Panics
    ///
    /// Panics if `mmap` reports success but returns a null pointer.
    #[cfg(unix)]
    pub fn map_readonly(path: &std::path::Path) -> io::Result<Arc<Self>> {
        use std::os::fd::AsRawFd;

        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::other("file length overflows usize, cannot mmap"))?;
        if len == 0 {
            return Err(io::Error::other("cannot mmap an empty file"));
        }
        // SAFETY: `fd` stays valid for the duration of this call (`file` is
        // not dropped until this function returns), and the mapping holds its
        // own reference to the file afterwards, so the fd need not stay open.
        // `len` is the file's real byte length from `metadata()` just above,
        // not a caller-supplied value that could map out of bounds.
        //
        // `MAP_SHARED`, not `MAP_PRIVATE`: Metal's
        // `newBufferWithBytesNoCopy` rejects a private copy-on-write mapping
        // of a file, but accepts a shared one — the same choice llama.cpp
        // (`llama-mmap.cpp`, `ggml-metal-device.m`) makes for its Metal path.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = std::ptr::NonNull::new(ptr.cast::<u8>())
            .expect("mmap reported success but returned a null pointer");
        Ok(Arc::new(Self {
            buf: None,
            mapped: Some(MappedRegion { ptr, len }),
            real_len: len,
            pool: None,
        }))
    }

    /// The logical bytes, excluding page padding.
    ///
    /// # Panics
    ///
    /// Panics if the storage invariant (exactly one of the owned or mapped
    /// backing present) was violated internally.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        if let Some(buf) = &self.buf {
            return &buf.as_slice()[..self.real_len];
        }
        #[cfg(unix)]
        if let Some(region) = &self.mapped {
            // SAFETY: `region.ptr`/`self.real_len` come from the `mmap` call
            // in `map_readonly`, so every byte in `[ptr, ptr + real_len)` is
            // mapped for as long as this `GpuBytes` — and hence the mapping —
            // is alive, which `&self` guarantees.
            return unsafe { std::slice::from_raw_parts(region.ptr.as_ptr(), self.real_len) };
        }
        panic!("GpuBytes allocation missing")
    }

    /// The page-aligned base pointer of the storage.
    ///
    /// # Panics
    ///
    /// Panics if the storage invariant was violated internally.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        if let Some(buf) = &self.buf {
            return buf.as_ptr();
        }
        #[cfg(unix)]
        if let Some(region) = &self.mapped {
            return region.ptr.as_ptr();
        }
        panic!("GpuBytes allocation missing")
    }

    /// The allocation length rounded up to a whole number of pages.
    ///
    /// # Panics
    ///
    /// Panics if the storage invariant was violated internally.
    #[must_use]
    pub fn padded_len(&self) -> usize {
        if let Some(buf) = &self.buf {
            return buf.len();
        }
        #[cfg(unix)]
        if let Some(region) = &self.mapped {
            return round_up_to_page(region.len);
        }
        panic!("GpuBytes allocation missing")
    }
}

impl Drop for GpuBytes {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            if let Some(pool) = &self.pool {
                GpuBytesPool {
                    inner: Arc::clone(pool),
                }
                .put(buf);
            }
            return;
        }
        #[cfg(unix)]
        if let Some(region) = self.mapped.take() {
            // SAFETY: `region.ptr`/`region.len` are exactly the pointer and
            // length from `map_readonly`'s `mmap` call — `munmap` requires
            // the same length, not a rounded one. Dropping this `GpuBytes`
            // means no other owner can still reference the mapping.
            unsafe {
                libc::munmap(region.ptr.as_ptr().cast(), region.len);
            }
        }
    }
}

impl std::ops::Deref for GpuBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// An explicit `(storage, offset, len)` view into a shared [`GpuBytes`].
///
/// A mapping created by [`GpuBytes::map_readonly`] covers a whole file, and
/// individual tensors start at arbitrary, not necessarily page-aligned,
/// offsets within it. The owned constructors always start at offset zero.
pub struct GpuByteSpan {
    storage: Arc<GpuBytes>,
    offset: usize,
    len: usize,
}

impl GpuByteSpan {
    /// Creates a span covering `len` bytes at `offset` of `storage`.
    ///
    /// # Errors
    ///
    /// Returns an error if `offset + len` overflows `usize` or exceeds
    /// `storage.padded_len()`.
    pub fn new(storage: Arc<GpuBytes>, offset: usize, len: usize) -> io::Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| io::Error::other("GpuByteSpan: offset + len overflows usize"))?;
        let padded_len = storage.padded_len();
        if end > padded_len {
            return Err(io::Error::other(format!(
                "GpuByteSpan out of bounds: offset {offset} + len {len} > padded_len {padded_len}"
            )));
        }
        Ok(Self {
            storage,
            offset,
            len,
        })
    }

    #[must_use]
    pub fn logical_offset(&self) -> usize {
        self.offset
    }

    #[must_use]
    pub fn logical_len(&self) -> usize {
        self.len
    }

    /// The page-aligned base of the whole underlying storage, not a pointer
    /// already advanced by [`Self::logical_offset`]. GPU buffer bindings
    /// (e.g. Metal's `setBuffer:offset:atIndex:`) take the base allocation
    /// and apply the offset themselves.
    #[must_use]
    pub fn base_ptr(&self) -> *const u8 {
        self.storage.as_ptr()
    }

    /// The shared storage this span borrows from. Callers must keep it alive
    /// for as long as any GPU binding built from this span is in use.
    #[must_use]
    pub fn storage(&self) -> &Arc<GpuBytes> {
        &self.storage
    }

    /// The bytes this span covers.
    ///
    /// # Panics
    ///
    /// Panics if `storage`'s own invariant was violated internally (see
    /// [`GpuBytes::as_slice`]).
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `Self::new` validated `offset + len <=
        // storage.padded_len()`, so every byte in this range is mapped —
        // either real data, or the kernel-zeroed tail of the final page when
        // the span extends past the file's real length.
        unsafe { std::slice::from_raw_parts(self.storage.as_ptr().add(self.offset), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_slice_returns_exact_original_data_no_padding() {
        let data = vec![0xAB; 100]; // not a page multiple
        let gb = GpuBytes::from_slice(&data);
        assert_eq!(gb.as_slice(), data.as_slice());
        assert_eq!(gb.as_slice().len(), 100);
    }

    #[test]
    fn pointer_and_padded_len_are_page_aligned() {
        let data = vec![0x11; 66]; // IQ2_XXS block size
        let gb = GpuBytes::from_slice(&data);
        let page = page_size();
        assert_eq!(
            gb.as_ptr() as usize % page,
            0,
            "pointer must be page-aligned"
        );
        assert_eq!(
            gb.padded_len() % page,
            0,
            "padded length must be a whole number of pages"
        );
        assert!(
            gb.padded_len() >= 66,
            "padded length must cover the real data"
        );
    }

    #[test]
    fn data_exactly_one_page_still_gets_correct_real_len() {
        let page = page_size();
        let data = vec![0x42; page]; // exactly one page: div_ceil edge case
        let gb = GpuBytes::from_slice(&data);
        assert_eq!(gb.as_slice().len(), page);
        assert_eq!(
            gb.padded_len(),
            page,
            "no extra padding needed when already exact"
        );
        assert_eq!(gb.as_slice(), data.as_slice());
    }

    #[test]
    fn deref_matches_as_slice() {
        let data = vec![7u8, 8, 9];
        let gb = GpuBytes::from_slice(&data);
        assert_eq!(&*gb, data.as_slice());
    }

    #[test]
    #[should_panic(expected = "data must not be empty")]
    fn empty_data_panics() {
        let _ = GpuBytes::from_slice(&[]);
    }

    /// Every `Arc` clone sees the same data, and the allocation survives
    /// until the last one drops.
    #[test]
    fn survives_arc_sharing_and_repeated_alloc_drop_cycles() {
        for i in 0..1000 {
            #[allow(clippy::cast_possible_truncation)] // i % 256 always fits u8
            let byte = (i % 256) as u8;
            let data = vec![byte; 200 + i % 50];
            let shared = std::sync::Arc::new(GpuBytes::from_slice(&data));
            let a = std::sync::Arc::clone(&shared);
            let b = std::sync::Arc::clone(&shared);
            assert_eq!(a.as_slice(), data.as_slice());
            assert_eq!(b.as_slice(), data.as_slice());
            drop(shared);
            assert_eq!(
                a.as_slice(),
                data.as_slice(),
                "still valid after one Arc dropped"
            );
        }
    }

    #[test]
    fn pooled_bytes_reuse_exact_allocation() {
        let pool = GpuBytesPool::new(16 * 1024);
        let first = GpuBytes::from_slice_in(&pool, &[7; 100]);
        let ptr = first.as_ptr();
        drop(first);
        assert!(pool.retained_bytes() > 0);
        let second = GpuBytes::from_slice_in(&pool, &[9; 100]);
        assert_eq!(second.as_ptr(), ptr);
        assert_eq!(second.as_slice(), &[9; 100]);
    }

    #[test]
    fn pool_budget_drops_excess_blocks() {
        let pool = GpuBytesPool::new(1);
        let bytes = GpuBytes::from_slice_in(&pool, &[1; 100]);
        drop(bytes);
        assert_eq!(pool.retained_bytes(), 0);
    }

    #[test]
    fn pooled_bytes_preserve_real_length_and_padding() {
        let pool = GpuBytesPool::default();
        let bytes = GpuBytes::from_slice_in(&pool, &[0xAB; 66]);
        assert_eq!(bytes.as_slice(), &[0xAB; 66]);
        assert_eq!(bytes.padded_len() % page_size(), 0);
    }

    /// Writes `data` to a fresh temp file and returns its path.
    #[cfg(unix)]
    fn write_temp_file(data: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "inkwell-bytes-test-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        std::fs::write(&path, data).expect("write temp file");
        path
    }

    #[cfg(unix)]
    #[test]
    fn map_readonly_reads_back_exact_real_file_contents() {
        #[allow(clippy::cast_possible_truncation)] // i % 251 < 251, always fits u8
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let path = write_temp_file(&data);
        let mapped = GpuBytes::map_readonly(&path).expect("mmap should succeed");
        assert_eq!(mapped.as_slice(), data.as_slice());
        assert_eq!(
            mapped.as_ptr() as usize % page_size(),
            0,
            "mmap must return a page-aligned pointer"
        );
        std::fs::remove_file(&path).ok();
    }

    #[cfg(unix)]
    #[test]
    fn map_readonly_rejects_empty_and_missing_files() {
        let empty_path = write_temp_file(&[]);
        assert!(GpuBytes::map_readonly(&empty_path).is_err());
        std::fs::remove_file(&empty_path).ok();

        let missing = std::env::temp_dir().join("inkwell-bytes-does-not-exist-really");
        assert!(GpuBytes::map_readonly(&missing).is_err());
    }

    /// The mapping is unmapped exactly once, when the last `Arc` drops: a
    /// double-`munmap` or use-after-unmap surfaces here as corrupt reads or
    /// a crash.
    #[cfg(unix)]
    #[test]
    fn map_readonly_survives_arc_sharing_and_drop_cycles() {
        #[allow(clippy::cast_possible_truncation)] // i % 199 < 199, always fits u8
        let data: Vec<u8> = (0..3000u32).map(|i| (i % 199) as u8).collect();
        let path = write_temp_file(&data);
        let shared = GpuBytes::map_readonly(&path).expect("mmap should succeed");
        let a = Arc::clone(&shared);
        let b = Arc::clone(&shared);
        assert_eq!(a.as_slice(), data.as_slice());
        assert_eq!(b.as_slice(), data.as_slice());
        drop(shared);
        assert_eq!(
            a.as_slice(),
            data.as_slice(),
            "still valid after one Arc dropped"
        );
        drop(a);
        assert_eq!(b.as_slice(), data.as_slice(), "still valid, last Arc alive");
        drop(b);
        std::fs::remove_file(&path).ok();
    }

    /// A tensor beginning 17 bytes after a page boundary inside a larger
    /// mapped file.
    #[cfg(unix)]
    #[test]
    fn gpu_byte_span_tracks_a_non_page_aligned_tensor_offset() {
        let page = page_size();
        let tensor_len = 200;
        let mut data = vec![0u8; page + 17 + tensor_len + 50];
        for (i, byte) in data[page + 17..page + 17 + tensor_len]
            .iter_mut()
            .enumerate()
        {
            #[allow(clippy::cast_possible_truncation)] // i % 256 always fits u8
            let value = (i % 256) as u8;
            *byte = value;
        }
        let path = write_temp_file(&data);
        let mapped = GpuBytes::map_readonly(&path).expect("mmap should succeed");

        let span = GpuByteSpan::new(Arc::clone(&mapped), page + 17, tensor_len)
            .expect("span within bounds");
        assert_eq!(span.logical_offset(), page + 17);
        assert_eq!(span.logical_len(), tensor_len);
        assert_eq!(
            span.base_ptr() as usize % page,
            0,
            "base_ptr must be the page-aligned mapping base, not offset-adjusted"
        );
        assert_eq!(span.as_slice(), &data[page + 17..page + 17 + tensor_len]);
        std::fs::remove_file(&path).ok();
    }

    #[cfg(unix)]
    #[test]
    fn gpu_byte_span_rejects_out_of_bounds_and_overflowing_ranges() {
        let data = vec![0u8; 4096];
        let path = write_temp_file(&data);
        let mapped = GpuBytes::map_readonly(&path).expect("mmap should succeed");
        let padded_len = mapped.padded_len();

        assert!(GpuByteSpan::new(Arc::clone(&mapped), padded_len - 10, 20).is_err());
        assert!(GpuByteSpan::new(Arc::clone(&mapped), usize::MAX, 1).is_err());
        assert!(GpuByteSpan::new(Arc::clone(&mapped), 0, padded_len).is_ok());
        std::fs::remove_file(&path).ok();
    }
}
