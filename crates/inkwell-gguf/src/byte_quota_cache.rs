//! CPU-side, byte-budget-bounded cache of raw expert weight slices, for
//! streaming a model whose experts do not all fit in RAM.
//!
//! Deliberately architecture-agnostic: entries are keyed on `(tensor name,
//! expert index)` rather than on any model's notion of layer or role, so any
//! model crate can use it against any expert-packed GGUF tensor without a
//! dependency between them.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use inkwell_bytes::{GpuBytes, GpuBytesPool};

use crate::error::GgufError;
use crate::{GgufFile, TensorInfo, read_expert_slice_pooled};

type PooledRead = Result<(GpuBytes, u64), GgufError>;

/// Where one batch of expert reads spent its time. Recorded so the single
/// `record_expert_read` wall clock cannot be misread as disk latency when it
/// is really scheduling: `queue_wait_micros` and `syscall_micros` are the
/// worst single job of the batch, not a sum over jobs, so together they
/// bound the batch's critical path rather than its total CPU.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReadBatchStats {
    /// Wall time of the whole call, hits and misses alike.
    pub total_micros: u64,
    /// Longest delay any one job waited before a worker began it.
    pub queue_wait_micros: u64,
    /// Longest time any one job spent inside its read.
    pub syscall_micros: u64,
    /// Cache bookkeeping: insertion and eviction, with no I/O included.
    pub cache_maintenance_micros: u64,
    /// Misses actually read from disk in this batch.
    pub jobs: u64,
    /// Worker threads started to serve this batch.
    pub worker_starts: u64,
}

/// Independent seek/read view over one shared file descriptor. `read_at`
/// avoids mutating the descriptor's shared cursor, so bounded worker threads
/// can read different expert slices without opening a new descriptor or
/// racing on `seek`.
#[cfg(unix)]
pub(crate) struct PositionedFile {
    pub(crate) file: Arc<File>,
    pub(crate) position: u64,
}

#[cfg(unix)]
impl Read for PositionedFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.file.read_at(buf, self.position)?;
        self.position = self
            .position
            .saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
        Ok(read)
    }
}

#[cfg(unix)]
impl Seek for PositionedFile {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        let next = match from {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(offset) => {
                let len = self.file.metadata()?.len();
                len.checked_add_signed(offset)
            }
        }
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek overflow"))?;
        self.position = next;
        Ok(next)
    }
}

/// `(tensor name, expert index)`. Exported so a GPU-side cache one tier up
/// can key its device handles the same way.
pub type ExpertKey = (String, usize);

/// LFRU eviction rank, ordered coldest-first: frequency (`heat`) is the
/// primary signal and the `clock` of the last touch breaks ties, so among
/// equally-hot entries the least recently used goes first. The key is the
/// final tiebreaker only to make the order total, and therefore the choice
/// of victim deterministic.
type ByteEvictionRank = (u32, u32, ExpertKey);

/// LFRU-evicting cache of raw, still-quantized expert byte slices. When a
/// read pushes `resident_bytes` over `budget_bytes`, the resident entry with
/// the lowest `ByteEvictionRank` is evicted first, so repeatedly routed experts
/// stay resident even when fetched less recently than a one-off.
///
/// Models the disk-to-RAM leg only; it is not GPU-aware.
pub struct ByteQuotaCache {
    entries: HashMap<ExpertKey, Arc<GpuBytes>>,
    heat: HashMap<ExpertKey, u32>,
    /// Resident entries ordered coldest-first, so eviction pops a victim
    /// instead of scanning every entry to find one. Kept in step with
    /// `entries` by `touch_entry` and `insert_entry`.
    eviction_index: std::collections::BTreeSet<ByteEvictionRank>,
    /// Each resident entry's current rank, so a hit can remove the exact
    /// stale rank from `eviction_index` before inserting its new one.
    eviction_ranks: HashMap<ExpertKey, ByteEvictionRank>,
    clock: u32,
    budget_bytes: usize,
    resident_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pool: GpuBytesPool,
    /// Optional speculative reader (see [`ExpertPrefetcher`]) — consulted
    /// before real disk I/O on every miss, never a source of truth.
    prefetcher: Option<Arc<ExpertPrefetcher>>,
}

/// One speculative read request: everything a worker thread needs, all
/// owned, so nothing borrows the `GgufFile`/`TensorInfo` the caller holds.
struct PrefetchRequest {
    key: ExpertKey,
    /// Index into the prefetcher's shard file handles. A single-file model
    /// only ever uses `0`.
    shard: usize,
    offset: u64,
    len: usize,
    /// Which speculation round asked for these bytes, monotone in the order
    /// the consumer will want them. See [`ExpertPrefetcher::request_in_round`]
    /// and [`ExpertPrefetcher::clear_landing_before`].
    round: u64,
}

/// One landed speculative read, tagged with the round that asked for it so
/// [`ExpertPrefetcher::clear_landing_before`] can drop the rounds that are
/// already spent without touching the ones still ahead of their consumer.
struct Landed {
    round: u64,
    bytes: Arc<GpuBytes>,
}

/// Landed and still-in-flight speculative reads under one lock, so a
/// consumer can wait for the "in flight → landed" transition without racing
/// the worker between two separate maps.
#[derive(Default)]
struct PrefetchState {
    landing: HashMap<ExpertKey, Landed>,
    /// `landing`'s total byte length, kept incrementally so admission is a
    /// comparison rather than a walk of the map.
    landing_bytes: usize,
    inflight: HashSet<ExpertKey>,
}

impl PrefetchState {
    fn take_landed(&mut self, key: &ExpertKey) -> Option<Arc<GpuBytes>> {
        let landed = self.landing.remove(key)?;
        self.landing_bytes = self.landing_bytes.saturating_sub(landed.bytes.len());
        Some(landed.bytes)
    }
}

/// How many reader threads an [`ExpertPrefetcher`] starts. Read once, at
/// construction.
///
/// Default 4 (or fewer on a smaller machine), from the interleaved A/B on the
/// real split: 1 thread left the demand path blocked 409-461 ms per 6-token
/// run, 2 threads 94 ms, 4 threads 25-28 ms and the fastest steps
/// (0.799-0.810 s vs 0.887-0.911 s) at no RSS cost. Past 4 there is nothing
/// left to hide. `INKWELL_PREFETCH_THREADS=1` is the A/B baseline.
fn prefetch_threads() -> usize {
    std::env::var("INKWELL_PREFETCH_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(1, |cores| cores.get().min(4))
        })
        .max(1)
}

/// Background reader for experts a predictor expects to be routed to.
/// Results land in a map the demand path checks before touching the disk, so
/// a correct prediction turns a blocking read into a lookup and a wrong one
/// costs only bandwidth, never correctness: the bytes are the same bytes,
/// read from the same offsets, and only the *real* route ever consumes them.
///
/// Neither the `ByteQuotaCache` nor any GPU cache is shared across threads.
/// The mutex here guards only map insertions and removals: no I/O and no GPU
/// call is ever made while it is held.
///
/// N workers drain the one queue, each `pread`ing its own request off the
/// shared descriptors; see `prefetch_threads` for the width and why. The
/// landing budget is unaffected — it bounds *landed* bytes, which is one
/// prediction round however many threads read it.
pub struct ExpertPrefetcher {
    state: Mutex<PrefetchState>,
    /// Signalled whenever a key leaves `inflight` — landed, dropped or
    /// failed. Waiters re-check the state; they never trust the signal.
    landed: Condvar,
    sender: Sender<PrefetchRequest>,
    max_landing_entries: usize,
    max_landing_bytes: usize,
    /// Speculative reads handed to the worker.
    pub issued: AtomicU64,
    /// Speculative reads a real miss later consumed (the useful ones).
    pub consumed: AtomicU64,
    /// Wall time the demand path spent blocked inside [`Self::take_waiting`]
    /// — the part of a speculative read that did *not* manage to hide behind
    /// compute. `issued`/`consumed` say whether prediction paid off; this
    /// says whether it started early enough.
    pub wait_micros: AtomicU64,
}

impl ExpertPrefetcher {
    /// Caps how many completed but unconsumed reads may sit in the landing
    /// area, so a mispredicting run cannot grow a second unbounded RAM cache
    /// behind the budgeted one.
    const LANDING_CAP: usize = 64;

    /// Upper bound on how long the demand path will wait for an in-flight
    /// speculative read before giving up and reading the bytes itself. Only
    /// reachable if the worker thread has died; a decode loop must not wedge
    /// because a speculative optimization went wrong.
    const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

    /// Spawns the detached reader threads (`prefetch_threads` of them)
    /// against their own file descriptor.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `path` can't be opened.
    pub fn new(path: &Path, pool: &GpuBytesPool) -> Result<Arc<Self>, GgufError> {
        Self::spawn(
            std::slice::from_ref(&path.to_path_buf()),
            pool,
            Self::LANDING_CAP,
            usize::MAX,
            prefetch_threads(),
        )
    }

    /// Multi-shard form, for a split GGUF whose expert tensors do not all
    /// live in the same file: one file descriptor per shard, addressed by
    /// the `shard` argument of [`Self::request_in`].
    ///
    /// `max_landing_bytes` bounds the RAM completed-but-unconsumed reads may
    /// hold. Speculation is only allowed to move a read earlier in time, not
    /// to raise the process's steady-state footprint, so callers size this
    /// to the working set of a single prediction round rather than leaving
    /// it open-ended.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any shard can't be opened.
    pub fn new_shards(
        paths: &[PathBuf],
        pool: &GpuBytesPool,
        max_landing_bytes: usize,
    ) -> Result<Arc<Self>, GgufError> {
        Self::spawn(
            paths,
            pool,
            usize::MAX,
            max_landing_bytes,
            prefetch_threads(),
        )
    }

    fn spawn(
        paths: &[PathBuf],
        pool: &GpuBytesPool,
        max_landing_entries: usize,
        max_landing_bytes: usize,
        threads: usize,
    ) -> Result<Arc<Self>, GgufError> {
        let files = paths
            .iter()
            .map(|path| File::open(path).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        let (sender, receiver) = std::sync::mpsc::channel::<PrefetchRequest>();
        let prefetcher = Arc::new(Self {
            state: Mutex::new(PrefetchState::default()),
            landed: Condvar::new(),
            sender,
            max_landing_entries,
            max_landing_bytes,
            issued: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            wait_micros: AtomicU64::new(0),
        });
        let receiver = Arc::new(Mutex::new(receiver));
        for worker in 0..threads.max(1) {
            let worker_ref = Arc::downgrade(&prefetcher);
            let receiver = Arc::clone(&receiver);
            let files = files.clone();
            let pool = pool.clone();
            std::thread::Builder::new()
                .name(format!("inkwell-prefetch-{worker}"))
                .spawn(move || {
                    // The lock is held only across `recv`, so a worker that got a
                    // request releases it before reading: N workers really do
                    // drain the one queue in parallel.
                    while let Ok(request) = {
                        let receiver = receiver.lock().expect("prefetch queue poisoned");
                        receiver.recv()
                    } {
                        // A weak ref, so dropping the prefetcher ends the
                        // thread instead of keeping its landing buffers alive
                        // for the whole process.
                        let Some(me) = worker_ref.upgrade() else {
                            return;
                        };
                        #[cfg(unix)]
                        let read = match files.get(request.shard) {
                            Some(file) => {
                                let mut reader = PositionedFile {
                                    file: Arc::clone(file),
                                    position: request.offset,
                                };
                                GpuBytes::from_reader_in(&pool, &mut reader, request.len)
                            }
                            None => Err(std::io::Error::other("prefetch shard out of range")),
                        };
                        #[cfg(not(unix))]
                        let read = {
                            let _ = &files;
                            Err(std::io::Error::other("prefetch requires unix pread"))
                        };
                        {
                            let mut state = me.state.lock().expect("prefetch state poisoned");
                            // A failed speculative read is not an error: the
                            // demand path will read it for real. Neither is a
                            // read the landing area has no room for.
                            if let Ok(bytes) = read
                                && state.landing.len() < me.max_landing_entries
                                && state.landing_bytes.saturating_add(bytes.len())
                                    <= me.max_landing_bytes
                            {
                                state.landing_bytes += bytes.len();
                                state.landing.insert(
                                    request.key.clone(),
                                    Landed {
                                        round: request.round,
                                        bytes: Arc::new(bytes),
                                    },
                                );
                            }
                            state.inflight.remove(&request.key);
                        }
                        // Outside the lock: a waiter woken here must be able to
                        // take it immediately.
                        me.landed.notify_all();
                    }
                })
                .map_err(GgufError::from)?;
        }
        Ok(prefetcher)
    }

    /// [`Self::request_in`] against shard `0` — the whole file, for a
    /// single-file model.
    pub fn request(&self, requests: impl IntoIterator<Item = (ExpertKey, u64, usize)>) {
        self.request_in(0, requests);
    }

    /// [`Self::request_in_round`] with every read tagged round `0` — the
    /// single-round shape, where [`Self::clear_landing`] drops the previous
    /// round wholesale.
    pub fn request_in(
        &self,
        shard: usize,
        requests: impl IntoIterator<Item = (ExpertKey, u64, usize)>,
    ) {
        self.request_in_round(shard, 0, requests);
    }

    /// Queues `(key, offset, len)` reads against shard `shard`, skipping any
    /// key already landed or already in flight. Never blocks on I/O.
    ///
    /// `round` tags whatever lands, and is the only thing that lets two
    /// speculation rounds be in flight at once: a caller that runs a second,
    /// further-ahead round tags it with the round its consumer will be in
    /// when it wants the bytes, and then clears with
    /// [`Self::clear_landing_before`] instead of [`Self::clear_landing`].
    /// Rounds must be non-decreasing in the order their consumers will ask
    /// for them.
    ///
    /// The dedup is round-blind on purpose: a key already landed or in flight
    /// for an earlier round is *not* re-read for a later one, so two rounds
    /// that predict the same expert cost one read. A landed entry a later
    /// round asks for again has its tag *raised* to that round — the bytes
    /// are wanted later than the round that fetched them thought, and
    /// clearing them at the earlier round's expiry would only send the demand
    /// path back to the disk for bytes already in hand.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    pub fn request_in_round(
        &self,
        shard: usize,
        round: u64,
        requests: impl IntoIterator<Item = (ExpertKey, u64, usize)>,
    ) {
        for (key, offset, len) in requests {
            {
                let mut state = self.state.lock().expect("prefetch state poisoned");
                if let Some(landed) = state.landing.get_mut(&key) {
                    landed.round = landed.round.max(round);
                    continue;
                }
                if !state.inflight.insert(key.clone()) {
                    continue;
                }
            }
            if self
                .sender
                .send(PrefetchRequest {
                    key: key.clone(),
                    shard,
                    offset,
                    len,
                    round,
                })
                .is_err()
            {
                // The worker is gone, so nothing will ever clear this
                // reservation: drop it here, or a later `take_waiting` would
                // block on a read that is never going to happen.
                self.state
                    .lock()
                    .expect("prefetch state poisoned")
                    .inflight
                    .remove(&key);
                self.landed.notify_all();
                return; // demand path still correct
            }
            self.issued.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Removes and returns `key`'s speculatively-read bytes, if the worker
    /// finished them in time. Never blocks.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    #[must_use]
    pub fn take(&self, key: &ExpertKey) -> Option<Arc<GpuBytes>> {
        let taken = self
            .state
            .lock()
            .expect("prefetch state poisoned")
            .take_landed(key);
        if taken.is_some() {
            self.consumed.fetch_add(1, Ordering::Relaxed);
        }
        taken
    }

    /// [`Self::take`], but waits out a read that is still in flight instead
    /// of reporting a miss.
    ///
    /// Waiting is the difference between overlapping a read and duplicating
    /// it: without it, a demand path that catches up with the worker reads
    /// the same span a second time and speculation makes the run *slower*.
    /// [`None`] still means "nothing was speculated for this key" — never
    /// "not yet" — so the caller's own read stays the source of truth.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    #[must_use]
    pub fn take_waiting(&self, key: &ExpertKey) -> Option<Arc<GpuBytes>> {
        let started = std::time::Instant::now();
        let mut state = self.state.lock().expect("prefetch state poisoned");
        let taken = loop {
            if let Some(bytes) = state.take_landed(key) {
                self.consumed.fetch_add(1, Ordering::Relaxed);
                break Some(bytes);
            }
            if !state.inflight.contains(key) {
                break None;
            }
            let (next, timeout) = self
                .landed
                .wait_timeout(state, Self::WAIT_TIMEOUT)
                .expect("prefetch state poisoned");
            state = next;
            if timeout.timed_out() {
                break None;
            }
        };
        drop(state);
        self.wait_micros.fetch_add(
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        taken
    }

    /// Drops every landed-but-unconsumed read, freeing its RAM.
    ///
    /// The single-round form: whatever a round predicted and the real route
    /// then did not ask for is a mispredict, and holding it any longer would
    /// only crowd out the next round's reads. In-flight reads are left alone
    /// — they are already paid for.
    ///
    /// A caller with more than one round in flight must use
    /// [`Self::clear_landing_before`] instead; this one cannot tell a spent
    /// round from a round whose consumer has not run yet.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    pub fn clear_landing(&self) {
        let mut state = self.state.lock().expect("prefetch state poisoned");
        state.landing.clear();
        state.landing_bytes = 0;
    }

    /// [`Self::clear_landing`] restricted to rounds strictly older than
    /// `round`: entries tagged `round` or later survive.
    ///
    /// This is what makes two rounds in flight possible. With one round a
    /// clear-all at each round's start was exact — the only thing in the
    /// landing area was the previous round's leftovers. With a second,
    /// further-ahead round the landing area holds bytes for a layer that has
    /// not run yet, and dropping those would throw away precisely the reads
    /// the deeper lookahead exists to start early. The caller tags each round
    /// with the round its consumer will be in and clears with the round now
    /// executing, so "spent" is decided by the tag rather than by arrival
    /// order.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    pub fn clear_landing_before(&self, round: u64) {
        let mut state = self.state.lock().expect("prefetch state poisoned");
        let mut freed = 0usize;
        state.landing.retain(|_, landed| {
            if landed.round < round {
                freed += landed.bytes.len();
                false
            } else {
                true
            }
        });
        state.landing_bytes = state.landing_bytes.saturating_sub(freed);
    }

    /// RAM currently held by landed-but-unconsumed speculative reads.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the prefetcher's
    /// short bookkeeping lock, poisoning it.
    #[must_use]
    pub fn landing_bytes(&self) -> usize {
        self.state
            .lock()
            .expect("prefetch state poisoned")
            .landing_bytes
    }
}

impl ByteQuotaCache {
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            heat: HashMap::new(),
            eviction_index: std::collections::BTreeSet::new(),
            eviction_ranks: HashMap::new(),
            clock: 0,
            budget_bytes,
            resident_bytes: 0,
            hits: 0,
            misses: 0,
            pool: GpuBytesPool::default(),
            prefetcher: None,
        }
    }

    /// Attaches a speculative reader whose landed results this cache will
    /// consume before doing real disk I/O. Detach with `None`.
    pub fn set_prefetcher(&mut self, prefetcher: Option<Arc<ExpertPrefetcher>>) {
        self.prefetcher = prefetcher;
    }

    #[must_use]
    pub fn prefetcher(&self) -> Option<&Arc<ExpertPrefetcher>> {
        self.prefetcher.as_ref()
    }

    /// Whether `key`'s bytes are RAM-resident, without the heat and recency
    /// side effects of `get_or_read*`. A prefetcher uses this to skip
    /// speculative reads that would be wasted: a GPU-cache miss is usually a
    /// RAM-cache hit.
    #[must_use]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.entries.contains_key(key)
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[must_use]
    pub fn resident_entries(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Changes the byte budget at runtime, evicting immediately if the new
    /// budget is below current residency. Raising the budget is a no-op
    /// beyond the assignment — growth only happens lazily on future misses.
    ///
    /// For a runtime memory-pressure watcher: shrinking must free RAM right
    /// away, not wait for the next read.
    pub fn set_budget_bytes(&mut self, new_budget: usize) {
        self.budget_bytes = new_budget;
        self.evict_to_budget();
    }

    /// Returns `(tensor, expert_index)`'s raw quantized bytes, from cache on
    /// a hit or by reading `reader` into pooled storage on a miss, evicting
    /// the coldest entries if the read exceeds `budget_bytes`.
    ///
    /// An entry larger than the whole budget is still cached, exceeding the
    /// budget until the next miss evicts it.
    ///
    /// # Errors
    ///
    /// Returns whatever the pooled GGUF slice reader returns on a miss.
    pub fn get_or_read<R: Read + Seek>(
        &mut self,
        reader: &mut R,
        file: &GgufFile,
        tensor: &TensorInfo,
        expert_index: usize,
        total_file_len: u64,
    ) -> Result<Vec<u8>, GgufError> {
        let key = (tensor.name.clone(), expert_index);
        self.clock += 1;
        if let Some(bytes) = self.entries.get(&key).cloned() {
            self.hits += 1;
            self.touch_entry(key);
            return Ok(bytes.as_slice().to_vec());
        }
        self.misses += 1;

        let (bytes, _element_count) = read_expert_slice_pooled(
            reader,
            file,
            tensor,
            expert_index,
            total_file_len,
            &self.pool,
        )?;
        let bytes = Arc::new(bytes);
        self.insert_entry(key, Arc::clone(&bytes));
        self.evict_to_budget();
        Ok(bytes.as_slice().to_vec())
    }

    /// Batched form of [`Self::get_or_read`]: resolves every cache hit in
    /// `requests` first, then reads the misses concurrently in bounded
    /// batches. Results come back in the same order as `requests`.
    ///
    /// A routed expert selection is scattered across the tensor, so from the
    /// disk's point of view it is random access; issuing the reads
    /// concurrently keeps more than one request in the device queue at a
    /// time. Concurrency defaults to `min(available_parallelism, 8)` and can
    /// be overridden with `INKWELL_EXPERT_READ_CONCURRENCY`.
    ///
    /// # Errors
    ///
    /// Returns the first error encountered among the misses. Cache state is
    /// left consistent: only successfully-read misses are inserted, and hits
    /// recorded before the error stand.
    ///
    /// # Panics
    ///
    /// Panics if a read thread panics, propagated through `join`.
    pub fn get_or_read_many(
        &mut self,
        path: &Path,
        file: &GgufFile,
        requests: &[(&TensorInfo, usize)],
        total_file_len: u64,
    ) -> Result<Vec<Vec<u8>>, GgufError> {
        self.get_or_read_many_shared(path, file, requests, total_file_len)
            .map(|shared| {
                shared
                    .into_iter()
                    .map(|bytes| bytes.as_slice().to_vec())
                    .collect()
            })
    }

    /// Shared-byte variant of [`Self::get_or_read_many`]. Cache hits and
    /// newly-read misses retain one `Arc<GpuBytes>` allocation through the
    /// caller's upload batch instead of cloning a `Vec<u8>` for every
    /// returned position. The legacy method above remains available for
    /// callers that need owned vectors.
    ///
    /// # Errors
    ///
    /// Returns the first file or GGUF slice error from a miss.
    ///
    /// # Panics
    ///
    /// Panics if a worker thread panics while reading a miss.
    pub fn get_or_read_many_shared(
        &mut self,
        path: &Path,
        file: &GgufFile,
        requests: &[(&TensorInfo, usize)],
        total_file_len: u64,
    ) -> Result<Vec<Arc<GpuBytes>>, GgufError> {
        self.get_or_read_many_shared_with_stats(path, file, requests, total_file_len)
            .map(|(bytes, _stats)| bytes)
    }

    /// [`Self::get_or_read_many_shared`] plus a per-phase breakdown of the
    /// batch's cost. Returns exactly the same bytes; callers that only need
    /// the bytes should use the plain method.
    ///
    /// # Errors
    ///
    /// Returns the first file or GGUF slice error from a miss.
    ///
    /// # Panics
    ///
    /// Panics if a worker thread panics while reading a miss.
    // The miss path reads, inserts and evicts as one unit over the same
    // `requests` slice; splitting it would only move the length elsewhere.
    #[allow(clippy::too_many_lines)]
    pub fn get_or_read_many_shared_with_stats(
        &mut self,
        path: &Path,
        file: &GgufFile,
        requests: &[(&TensorInfo, usize)],
        total_file_len: u64,
    ) -> Result<(Vec<Arc<GpuBytes>>, ReadBatchStats), GgufError> {
        let batch_start = std::time::Instant::now();
        let mut stats = ReadBatchStats::default();
        let mut results: Vec<Option<Arc<GpuBytes>>> = vec![None; requests.len()];
        let mut miss_indices: Vec<usize> = Vec::new();

        self.clock += 1;
        for (i, &(tensor, expert_index)) in requests.iter().enumerate() {
            let key = (tensor.name.clone(), expert_index);
            if let Some(bytes) = self.entries.get(&key).cloned() {
                self.hits += 1;
                self.touch_entry(key);
                results[i] = Some(bytes);
            } else {
                miss_indices.push(i);
            }
        }

        // A miss the prefetcher already read speculatively costs a lookup
        // instead of a disk read. Still counted as a miss, since the bytes
        // were not resident when routing asked for them; the prefetcher's
        // `consumed` counter is what says how often prediction paid off.
        if self.prefetcher.is_some() {
            let mut still_missing = Vec::with_capacity(miss_indices.len());
            for i in miss_indices {
                let (tensor, expert_index) = requests[i];
                let key = (tensor.name.clone(), expert_index);
                let landed = self
                    .prefetcher
                    .as_ref()
                    .expect("checked just above")
                    .take(&key);
                if let Some(bytes) = landed {
                    self.hits += 1;
                    self.insert_entry(key, Arc::clone(&bytes));
                    results[i] = Some(bytes);
                } else {
                    still_missing.push(i);
                }
            }
            miss_indices = still_missing;
        }

        if !miss_indices.is_empty() {
            self.misses += miss_indices.len() as u64;
            // Keep the request queue parallel but bounded: one thread per
            // miss would let a single routed batch open a file handle and
            // allocation per expert per projection all at once.
            let concurrency = std::env::var("INKWELL_EXPERT_READ_CONCURRENCY")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&value| value > 0)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map_or(4, |parallelism| parallelism.get().clamp(2, 8))
                });
            let mut miss_results = Vec::with_capacity(miss_indices.len());
            let pool = self.pool.clone();
            #[cfg(unix)]
            let shared_file = Arc::new(File::open(path).map_err(GgufError::from)?);
            // Readahead hints for every miss range before any read thread
            // spins up, so the device queue fills while the scope is still
            // being set up. Best-effort; a no-op where unsupported.
            #[cfg(unix)]
            for &i in &miss_indices {
                let (tensor, expert_index) = requests[i];
                if let Some((offset, len)) =
                    crate::expert_slice_span(file, tensor, expert_index, total_file_len)
                {
                    inkwell_bytes::advise_readahead(&shared_file, offset, len);
                }
            }
            stats.jobs = miss_indices.len() as u64;
            for batch in miss_indices.chunks(concurrency) {
                stats.worker_starts += batch.len() as u64;
                let batch_results: Vec<(usize, PooledRead, Duration, Duration)> =
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = batch
                            .iter()
                            .map(|&i| {
                                let (tensor, expert_index) = requests[i];
                                let worker_pool = pool.clone();
                                #[cfg(unix)]
                                let worker_file = Arc::clone(&shared_file);
                                let submitted_at = std::time::Instant::now();
                                scope.spawn(move || {
                                    let queue_wait = submitted_at.elapsed();
                                    let read_start = std::time::Instant::now();
                                    #[cfg(unix)]
                                    let result = {
                                        let mut reader = PositionedFile {
                                            file: worker_file,
                                            position: 0,
                                        };
                                        read_expert_slice_pooled(
                                            &mut reader,
                                            file,
                                            tensor,
                                            expert_index,
                                            total_file_len,
                                            &worker_pool,
                                        )
                                    };
                                    #[cfg(not(unix))]
                                    let result = File::open(path)
                                        .map_err(GgufError::from)
                                        .and_then(|mut reader| {
                                            read_expert_slice_pooled(
                                                &mut reader,
                                                file,
                                                tensor,
                                                expert_index,
                                                total_file_len,
                                                &worker_pool,
                                            )
                                        });
                                    (i, result, queue_wait, read_start.elapsed())
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("expert read thread panicked"))
                            .collect()
                    });
                miss_results.extend(batch_results);
            }

            for (_, _, queue_wait, syscall) in &miss_results {
                stats.queue_wait_micros = stats
                    .queue_wait_micros
                    .max(u64::try_from(queue_wait.as_micros()).unwrap_or(u64::MAX));
                stats.syscall_micros = stats
                    .syscall_micros
                    .max(u64::try_from(syscall.as_micros()).unwrap_or(u64::MAX));
            }

            let maintenance_start = std::time::Instant::now();
            for (i, result, _, _) in miss_results {
                let (bytes, _element_count) = result?;
                let bytes = Arc::new(bytes);
                let (tensor, expert_index) = requests[i];
                let key = (tensor.name.clone(), expert_index);
                self.insert_without_evicting(key, Arc::clone(&bytes));
                results[i] = Some(bytes);
            }
            self.evict_to_budget();
            stats.cache_maintenance_micros =
                u64::try_from(maintenance_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        }

        stats.total_micros = u64::try_from(batch_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        Ok((
            results
                .into_iter()
                .map(|r| r.expect("every request resolved (hit or successful miss)"))
                .collect(),
            stats,
        ))
    }

    /// Adds a freshly-obtained entry (from a real read or a consumed
    /// prefetch) with the same bookkeeping the demand path uses, then
    /// evicts back to budget.
    fn insert_entry(&mut self, key: ExpertKey, bytes: Arc<GpuBytes>) {
        self.insert_without_evicting(key, bytes);
        self.evict_to_budget();
    }

    /// Adds an entry and its eviction rank without evicting, for callers
    /// that insert a whole batch and evict once at the end.
    fn insert_without_evicting(&mut self, key: ExpertKey, bytes: Arc<GpuBytes>) {
        self.resident_bytes += bytes.len();
        self.entries.insert(key.clone(), bytes);
        self.heat.insert(key.clone(), 1);
        self.remove_eviction_rank(&key);
        self.insert_eviction_rank(key);
    }

    /// Records a hit: raises the entry's heat and re-ranks it as the most
    /// recently used of its heat level.
    fn touch_entry(&mut self, key: ExpertKey) {
        *self.heat.entry(key.clone()).or_insert(0) += 1;
        self.remove_eviction_rank(&key);
        self.insert_eviction_rank(key);
    }

    fn remove_eviction_rank(&mut self, key: &ExpertKey) {
        if let Some(rank) = self.eviction_ranks.remove(key) {
            self.eviction_index.remove(&rank);
        }
    }

    fn insert_eviction_rank(&mut self, key: ExpertKey) {
        let rank = (
            self.heat.get(&key).copied().unwrap_or(0),
            self.clock,
            key.clone(),
        );
        self.eviction_index.insert(rank.clone());
        self.eviction_ranks.insert(key, rank);
    }

    fn evict_to_budget(&mut self) {
        while self.resident_bytes > self.budget_bytes {
            let Some(rank) = self.eviction_index.pop_first() else {
                break;
            };
            let (_, _, coldest) = rank;
            self.eviction_ranks.remove(&coldest);
            if let Some(evicted) = self.entries.remove(&coldest) {
                self.resident_bytes -= evicted.len();
            }
            self.heat.remove(&coldest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_expert_slice_raw;
    use std::io::Cursor;

    /// A tiny synthetic GGUF with one expert-packed `F32` tensor of shape
    /// `[4, 1, 4]`, each expert holding a distinct byte pattern.
    fn synthetic_gguf_with_experts() -> (GgufFile, Vec<u8>) {
        use crate::GgmlType;

        let in_dim = 4u64;
        let num_experts = 4u64;
        let bytes_per_expert = usize::try_from(in_dim).unwrap() * 4; // F32
        let alignment = crate::DEFAULT_ALIGNMENT;

        let mut data = Vec::new();
        for expert in 0..num_experts {
            for i in 0..in_dim {
                #[allow(clippy::cast_precision_loss)]
                let v = (expert * 100 + i) as f32;
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(
            data.len(),
            bytes_per_expert * usize::try_from(num_experts).unwrap()
        );

        let tensor = TensorInfo {
            name: "blk.0.ffn_gate_exps.weight".to_string(),
            shape: vec![in_dim, 1, num_experts],
            ggml_type: GgmlType::F32,
            offset: 0,
        };
        let file = GgufFile {
            version: 3,
            metadata: std::collections::HashMap::new(),
            tensors: vec![tensor],
            alignment,
            data_section_offset: 0,
        };
        (file, data)
    }

    /// Writes the synthetic experts to a real file (the prefetcher reads
    /// through a file descriptor, not a `Cursor`) and returns the path plus
    /// each expert's `(offset, len)`.
    fn synthetic_expert_file(tag: &str) -> (GgufFile, Vec<u8>, std::path::PathBuf) {
        let (file, data) = synthetic_gguf_with_experts();
        let path = std::env::temp_dir().join(format!(
            "inkwell_prefetch_{tag}_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &data).expect("write synthetic gguf to temp file");
        (file, data, path)
    }

    /// (a) A speculatively-read expert must be byte-for-byte what the demand
    /// path would have read. That equality is the whole quality argument:
    /// downstream, the bytes are handed to the same kernel with the same
    /// type and element count, so identical bytes mean identical output.
    ///
    /// Also proves `take_waiting` really waits — there is no sleep here, so
    /// a non-blocking `take` would usually find nothing.
    #[test]
    fn speculative_read_is_byte_identical_to_the_demand_read() {
        let (file, data, path) = synthetic_expert_file("identical");
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let prefetcher = ExpertPrefetcher::new_shards(
            std::slice::from_ref(&path),
            &GpuBytesPool::default(),
            1 << 20,
        )
        .expect("start prefetch worker");
        let key: ExpertKey = (tensor.name.clone(), 2);
        let (offset, len) =
            crate::expert_slice_span(&file, tensor, 2, total_len).expect("expert 2 span");
        prefetcher.request_in(0, [(key.clone(), offset, usize::try_from(len).unwrap())]);

        let speculative = prefetcher
            .take_waiting(&key)
            .expect("an in-flight speculative read is waited for, not skipped");
        let (demand, _) =
            read_expert_slice_raw(&mut Cursor::new(data), &file, tensor, 2, total_len)
                .expect("demand read");
        assert_eq!(
            speculative.as_slice(),
            &demand[..],
            "speculation must move a read in time, never change what it reads"
        );
        assert_eq!(prefetcher.consumed.load(Ordering::Relaxed), 1);
        assert_eq!(
            prefetcher.landing_bytes(),
            0,
            "a consumed read is handed over, not copied"
        );

        std::fs::remove_file(&path).ok();
    }

    /// (b) A wrong prediction is inert. Asking for a key nothing speculated
    /// returns `None` immediately — the caller reads it itself, exactly as
    /// with the feature off — and the mispredicted bytes are dropped by the
    /// next round's `clear_landing` instead of accumulating.
    #[test]
    fn a_wrong_prediction_costs_bandwidth_and_nothing_else() {
        let (file, data, path) = synthetic_expert_file("wrong");
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let prefetcher = ExpertPrefetcher::new_shards(
            std::slice::from_ref(&path),
            &GpuBytesPool::default(),
            1 << 20,
        )
        .expect("start prefetch worker");
        // Predict expert 0; the "real route" will ask for expert 3.
        let predicted: ExpertKey = (tensor.name.clone(), 0);
        let (offset, len) =
            crate::expert_slice_span(&file, tensor, 0, total_len).expect("expert 0 span");
        prefetcher.request_in(
            0,
            [(predicted.clone(), offset, usize::try_from(len).unwrap())],
        );

        let routed: ExpertKey = (tensor.name.clone(), 3);
        assert!(
            prefetcher.take_waiting(&routed).is_none(),
            "a key nothing speculated must not block: the demand path owns it"
        );

        // Let the mispredicted read land, then start the next round.
        while prefetcher.landing_bytes() == 0 {
            std::thread::yield_now();
        }
        prefetcher.clear_landing();
        assert_eq!(
            prefetcher.landing_bytes(),
            0,
            "mispredicted bytes are freed, not kept as a second cache"
        );
        assert_eq!(
            prefetcher.consumed.load(Ordering::Relaxed),
            0,
            "nothing wrong was ever consumed"
        );
        assert_eq!(prefetcher.issued.load(Ordering::Relaxed), 1);

        std::fs::remove_file(&path).ok();
    }

    /// Two rounds in flight: the round-tagged clear must free the round whose
    /// consumer has already run and keep the one whose consumer has not.
    ///
    /// This is the whole safety property of the second, further-ahead
    /// speculation round. Under the old clear-all, the deeper round's bytes
    /// were dropped by the very next round's start — which is to say the
    /// lookahead read the disk and then threw the result away. Dedup is
    /// checked in the same test because it is the same lock: a key a later
    /// round asks for again is not read twice, and its tag moves forward with
    /// the later round so the clear cannot take it early.
    #[test]
    fn a_live_later_round_survives_the_current_rounds_clear() {
        let (file, data, path) = synthetic_expert_file("rounds");
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let prefetcher = ExpertPrefetcher::new_shards(
            std::slice::from_ref(&path),
            &GpuBytesPool::default(),
            1 << 20,
        )
        .expect("start prefetch worker");
        let span = |expert: usize| {
            let (offset, len) =
                crate::expert_slice_span(&file, tensor, expert, total_len).expect("expert span");
            (
                (tensor.name.clone(), expert) as ExpertKey,
                offset,
                usize::try_from(len).unwrap(),
            )
        };
        let landed_count = || {
            prefetcher
                .state
                .lock()
                .expect("prefetch state")
                .landing
                .len()
        };
        // Round 5 is the layer now executing; round 6 is the layer after it,
        // speculated from inside round 5. Each is let land before the next
        // request so the dedup below is exercised against a *landed* key
        // rather than racing an in-flight one.
        prefetcher.request_in_round(0, 5, [span(0)]);
        while landed_count() < 1 {
            std::thread::yield_now();
        }
        prefetcher.request_in_round(0, 6, [span(1)]);
        while landed_count() < 2 {
            std::thread::yield_now();
        }
        // The same key again, from the later round: already in the landing
        // area, so it must not be read a second time.
        prefetcher.request_in_round(0, 6, [span(0)]);

        assert_eq!(
            prefetcher.issued.load(Ordering::Relaxed),
            2,
            "a key two rounds both predict is read once"
        );

        // Round 5 is still executing: nothing is spent yet.
        prefetcher.clear_landing_before(5);
        assert_eq!(
            prefetcher
                .state
                .lock()
                .expect("prefetch state")
                .landing
                .len(),
            2
        );

        // Round 6 is now executing. Round 5's leftovers go; round 6's stay —
        // including the shared key, whose tag round 6 raised.
        prefetcher.clear_landing_before(6);
        let state = prefetcher.state.lock().expect("prefetch state");
        assert_eq!(state.landing.len(), 2, "both keys belong to round 6");
        assert_eq!(
            state.landing_bytes,
            state.landing.values().map(|l| l.bytes.len()).sum::<usize>(),
            "the byte counter tracks what the retain actually kept"
        );
        drop(state);

        // And once round 6 is spent too, everything goes.
        prefetcher.clear_landing_before(7);
        assert_eq!(prefetcher.landing_bytes(), 0);

        std::fs::remove_file(&path).ok();
    }

    /// (c) Budget pressure. Speculation may only move a read earlier, never
    /// raise the process's footprint, so a read the landing budget has no
    /// room for is dropped rather than admitted. The consumer sees exactly
    /// what it sees for a wrong prediction — `None`, then its own read — so
    /// a too-small budget costs speed, never correctness.
    ///
    /// Nothing here touches a GPU cache: speculative bytes never enter one,
    /// which is the structural reason a mispredict cannot evict a
    /// resident-class entry (see `speculative_expert_keys` in
    /// `inkwell-model-inkling`).
    #[test]
    fn landing_budget_drops_reads_it_cannot_afford() {
        let (file, data, path) = synthetic_expert_file("budget");
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        // Each expert is 16 bytes; a budget of 8 can hold none of them.
        let prefetcher =
            ExpertPrefetcher::new_shards(std::slice::from_ref(&path), &GpuBytesPool::default(), 8)
                .expect("start prefetch worker");
        let key: ExpertKey = (tensor.name.clone(), 1);
        let (offset, len) =
            crate::expert_slice_span(&file, tensor, 1, total_len).expect("expert 1 span");
        prefetcher.request_in(0, [(key.clone(), offset, usize::try_from(len).unwrap())]);

        assert!(
            prefetcher.take_waiting(&key).is_none(),
            "a read too big for the landing budget is dropped, not held over budget"
        );
        assert_eq!(prefetcher.landing_bytes(), 0);
        assert_eq!(prefetcher.consumed.load(Ordering::Relaxed), 0);

        // And the demand path still gets the right bytes.
        let mut cache = ByteQuotaCache::new(1_000_000);
        let mut reader = Cursor::new(data.clone());
        let demanded = cache
            .get_or_read(&mut reader, &file, tensor, 1, total_len)
            .expect("demand read after a dropped speculation");
        let (direct, _) =
            read_expert_slice_raw(&mut Cursor::new(data), &file, tensor, 1, total_len)
                .expect("direct read");
        assert_eq!(demanded, direct);

        std::fs::remove_file(&path).ok();
    }

    /// (d) Multiple reader threads. N workers drain the one queue, and the
    /// bytes each key lands are the bytes the demand path would have read —
    /// whatever order the workers happen to finish in. Thread width may only
    /// change *when* a read happens, never what it returns.
    ///
    /// Run twice: at an explicit width, and through `new_shards`, which is
    /// the default path production takes (`INKWELL_PREFETCH_THREADS` unset,
    /// so `prefetch_threads()` picks it).
    #[test]
    fn two_workers_land_the_same_bytes_as_one() {
        let (file, data, path) = synthetic_expert_file("threads");
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let default_path = ExpertPrefetcher::new_shards(
            std::slice::from_ref(&path),
            &GpuBytesPool::default(),
            1 << 20,
        )
        .expect("start the default reader");
        let explicit_two = ExpertPrefetcher::spawn(
            std::slice::from_ref(&path),
            &GpuBytesPool::default(),
            usize::MAX,
            1 << 20,
            2,
        )
        .expect("start two prefetch workers");

        for prefetcher in [&default_path, &explicit_two] {
            for expert in 0..4 {
                let (offset, len) = crate::expert_slice_span(&file, tensor, expert, total_len)
                    .expect("expert span");
                prefetcher.request_in(
                    0,
                    [(
                        (tensor.name.clone(), expert),
                        offset,
                        usize::try_from(len).unwrap(),
                    )],
                );
            }

            // Taken in an order unrelated to the order they were queued in.
            for expert in [3, 0, 2, 1] {
                let key: ExpertKey = (tensor.name.clone(), expert);
                let speculative = prefetcher
                    .take_waiting(&key)
                    .expect("every queued read is landed or waited for");
                let (demand, _) = read_expert_slice_raw(
                    &mut Cursor::new(data.clone()),
                    &file,
                    tensor,
                    expert,
                    total_len,
                )
                .expect("demand read");
                assert_eq!(speculative.as_slice(), &demand[..], "expert {expert}");
            }
            assert_eq!(prefetcher.consumed.load(Ordering::Relaxed), 4);
            assert_eq!(prefetcher.landing_bytes(), 0);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn miss_then_hit_returns_identical_bytes() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;
        let mut reader = Cursor::new(data);
        let mut cache = ByteQuotaCache::new(1_000_000); // huge budget, no eviction

        let first = cache
            .get_or_read(&mut reader, &file, tensor, 2, total_len)
            .expect("read expert 2");
        assert_eq!(cache.hits, 0);
        assert_eq!(cache.misses, 1);

        let second = cache
            .get_or_read(&mut reader, &file, tensor, 2, total_len)
            .expect("cached read expert 2");
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.misses, 1);
        assert_eq!(first, second);
    }

    /// `get_or_read_many` needs a real on-disk file, since a `Cursor` cannot
    /// be shared across the read threads. Checks that the parallel path
    /// returns byte-identical results to the sequential one, preserves
    /// request order despite out-of-order completion, and accounts hits and
    /// misses correctly across a cold then warm batch.
    #[test]
    fn get_or_read_many_matches_sequential_and_preserves_order() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let path = std::env::temp_dir().join(format!(
            "inkwell_gguf_test_get_or_read_many_{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &data).expect("write synthetic gguf to temp file");

        // Ground truth: sequential single reads in the same order the batch
        // call will use. Unsorted, with a repeat, so order preservation
        // cannot pass by accidentally sorting on expert index.
        let order = [3usize, 0, 2, 2, 1];
        let mut sequential_cache = ByteQuotaCache::new(1_000_000);
        let mut reader = Cursor::new(data.clone());
        let expected: Vec<Vec<u8>> = order
            .iter()
            .map(|&e| {
                sequential_cache
                    .get_or_read(&mut reader, &file, tensor, e, total_len)
                    .expect("sequential ground-truth read")
            })
            .collect();

        let mut cache = ByteQuotaCache::new(1_000_000);
        let requests: Vec<(&TensorInfo, usize)> = order.iter().map(|&e| (tensor, e)).collect();
        let batched = cache
            .get_or_read_many(&path, &file, &requests, total_len)
            .expect("batched read");

        assert_eq!(
            batched, expected,
            "batched reads must match sequential ground truth, in order"
        );
        // Hit checks all happen before any read starts, so the two `2`
        // requests cannot see each other's result: every position in the
        // first batch is a miss, the repeat included.
        assert_eq!(cache.misses, order.len() as u64);
        assert_eq!(cache.hits, 0);

        // Second call, same requests: everything should now be a hit.
        let cached = cache
            .get_or_read_many(&path, &file, &requests, total_len)
            .expect("fully-cached batched read");
        assert_eq!(cached, expected);
        assert_eq!(
            cache.misses,
            order.len() as u64,
            "no new misses on a fully-warm batch"
        );
        assert_eq!(cache.hits, order.len() as u64);

        let shared = cache
            .get_or_read_many_shared(&path, &file, &requests, total_len)
            .expect("shared fully-cached batched read");
        assert_eq!(
            shared
                .iter()
                .map(|bytes| bytes.as_slice())
                .collect::<Vec<_>>(),
            expected.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            "shared cache results must match owned results byte-for-byte"
        );

        std::fs::remove_file(&path).ok();
    }

    /// The stats variant must attribute a batch's cost to phases without
    /// changing what the batch returns: same bytes, same order, and a job
    /// count matching the misses actually read from disk.
    #[test]
    fn batch_stats_attribute_phases_without_changing_results() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        let path = std::env::temp_dir().join(format!(
            "inkwell_gguf_test_batch_stats_{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &data).expect("write synthetic gguf to temp file");

        let order = [3usize, 0, 2, 2, 1];
        let requests: Vec<(&TensorInfo, usize)> = order.iter().map(|&e| (tensor, e)).collect();

        let mut cache = ByteQuotaCache::new(1_000_000);
        let (cold, cold_stats) = cache
            .get_or_read_many_shared_with_stats(&path, &file, &requests, total_len)
            .expect("cold batch with stats");
        let plain = cache
            .get_or_read_many_shared(&path, &file, &requests, total_len)
            .expect("warm batch without stats");
        assert_eq!(
            cold.iter().map(|b| b.as_slice()).collect::<Vec<_>>(),
            plain.iter().map(|b| b.as_slice()).collect::<Vec<_>>(),
            "the stats wrapper must not change returned bytes or their order"
        );

        assert_eq!(
            cold_stats.jobs,
            order.len() as u64,
            "every cold position is a read job"
        );
        assert!(
            cold_stats.total_micros > 0,
            "a real disk batch takes measurable time"
        );
        assert!(
            cold_stats.syscall_micros <= cold_stats.total_micros,
            "a phase cannot exceed the batch it belongs to: {cold_stats:?}"
        );
        assert!(
            cold_stats.queue_wait_micros <= cold_stats.total_micros,
            "a phase cannot exceed the batch it belongs to: {cold_stats:?}"
        );

        // A fully-warm batch reads nothing, so every read phase is zero.
        let (_, warm_stats) = cache
            .get_or_read_many_shared_with_stats(&path, &file, &requests, total_len)
            .expect("warm batch with stats");
        assert_eq!(warm_stats.jobs, 0);
        assert_eq!(warm_stats.syscall_micros, 0);
        assert_eq!(warm_stats.queue_wait_micros, 0);

        std::fs::remove_file(&path).ok();
    }

    /// Eviction must pick the coldest entry through an index that stays in
    /// step with `entries` on every hit and insert, not through a scan. The
    /// index is asserted directly: a stale rank left behind by a hit would
    /// still evict correctly here by luck, but would grow without bound.
    #[test]
    fn eviction_index_tracks_heat_and_contains_only_resident_entries() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;
        let mut reader = Cursor::new(data.clone());

        // Room for two 16-byte experts, so the third read must evict one.
        let mut cache = ByteQuotaCache::new(32);
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("read expert 0");
        cache
            .get_or_read(&mut reader, &file, tensor, 1, total_len)
            .expect("read expert 1");
        // A hit on 0 makes it hotter than 1, so 1 is the coldest.
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("hit expert 0");
        cache
            .get_or_read(&mut reader, &file, tensor, 2, total_len)
            .expect("read expert 2");

        let key = |e: usize| (tensor.name.clone(), e);
        assert!(
            cache.entries.contains_key(&key(0)),
            "hot entry must survive"
        );
        assert!(
            cache.entries.contains_key(&key(2)),
            "newest entry is resident"
        );
        assert!(
            !cache.entries.contains_key(&key(1)),
            "coldest entry is evicted"
        );

        assert_eq!(
            cache.eviction_index.len(),
            cache.entries.len(),
            "one rank per resident entry, no stale ranks from hits or evictions"
        );
        assert_eq!(cache.eviction_ranks.len(), cache.entries.len());
        assert!(
            cache
                .eviction_ranks
                .keys()
                .all(|k| cache.entries.contains_key(k)),
            "the rank map must never outlive its entries"
        );
        assert!(
            cache
                .eviction_ranks
                .values()
                .all(|rank| cache.eviction_index.contains(rank)),
            "both halves of the index must agree"
        );
    }

    #[test]
    fn tight_budget_forces_eviction_and_refetch_stays_correct() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;

        // Ground truth: one direct, uncached read per expert.
        let mut ground_truth = Vec::new();
        for expert in 0..4usize {
            let mut direct_reader = Cursor::new(data.clone());
            let (bytes, _) =
                read_expert_slice_raw(&mut direct_reader, &file, tensor, expert, total_len)
                    .expect("direct read");
            ground_truth.push(bytes);
        }

        let mut reader = Cursor::new(data);
        // Each expert is 16 bytes (4 x f32); a budget for ~1.5 of them
        // forces eviction on almost every distinct access.
        let mut cache = ByteQuotaCache::new(24);

        // Revisits experts after others have pushed them out, so expert 0's
        // second read is guaranteed to be a refetch rather than a hit.
        for &expert in &[0usize, 1, 2, 3, 0, 1, 2, 3, 0] {
            let got = cache
                .get_or_read(&mut reader, &file, tensor, expert, total_len)
                .expect("read expert");
            assert_eq!(
                got, ground_truth[expert],
                "refetched bytes for expert {expert} must match ground truth exactly"
            );
        }

        assert!(
            cache.misses > 4,
            "tight budget should force at least one real refetch beyond the first pass, got {} misses",
            cache.misses
        );
        assert!(
            cache.resident_bytes() <= 24 || cache.resident_entries() <= 2,
            "cache must not grow unbounded past the budget: {} bytes resident",
            cache.resident_bytes()
        );
    }

    #[test]
    fn generous_budget_never_evicts() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;
        let mut reader = Cursor::new(data);
        let mut cache = ByteQuotaCache::new(1_000_000);

        for &expert in &[0usize, 1, 2, 3, 0, 1, 2, 3] {
            cache
                .get_or_read(&mut reader, &file, tensor, expert, total_len)
                .expect("read expert");
        }
        assert_eq!(cache.misses, 4, "each distinct expert missed exactly once");
        assert_eq!(cache.hits, 4, "each repeat access hit the cache");
    }

    /// A repeatedly-routed expert must survive eviction pressure from a
    /// stream of one-off cold experts even though it was inserted first: its
    /// heat outweighs any single cold expert's.
    #[test]
    fn lfru_keeps_hot_expert_resident_over_cold_churn() {
        let (file, data) = synthetic_gguf_with_experts();
        let tensor = &file.tensors[0];
        let total_len = data.len() as u64;
        let mut reader = Cursor::new(data);
        // Each expert is 16 bytes; budget for exactly 2 experts at once.
        let mut cache = ByteQuotaCache::new(32);

        // Warm expert 0 before any other expert is ever touched.
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("warm miss");
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("warm hit");
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("warm hit");

        // Churn cold experts through the one remaining budget slot; each
        // forces an eviction.
        for &expert in &[1usize, 2, 3, 1, 2, 3] {
            cache
                .get_or_read(&mut reader, &file, tensor, expert, total_len)
                .expect("cold churn");
        }

        let misses_before = cache.misses;
        cache
            .get_or_read(&mut reader, &file, tensor, 0, total_len)
            .expect("expert 0 still resident");
        assert_eq!(
            cache.misses, misses_before,
            "expert 0 (heat 3) must still be resident after cold churn (heat 1 each) — \
             LFRU should not have evicted it"
        );
    }

    /// Forces eviction and refetch against a real multi-GB GGUF under a
    /// budget with room for only ~4 experts, then verifies every refetch is
    /// byte-identical to a direct, uncached read.
    #[test]
    #[ignore = "requires the ~9.78GB North-Mini-Code-1.0 IQ2_XXS GGUF under models/"]
    fn tight_quota_dry_run_against_real_north_mini_file() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
        let total_file_len = std::fs::metadata(&path).expect("stat GGUF").len();
        let file = std::fs::File::open(&path).expect("open GGUF");
        let gguf = GgufFile::parse(std::io::BufReader::new(file)).expect("parse GGUF");
        let tensor = gguf
            .tensor("blk.1.ffn_gate_exps.weight")
            .expect("real expert tensor present");

        let elements_per_expert =
            usize::try_from(tensor.shape[0]).unwrap() * usize::try_from(tensor.shape[1]).unwrap();
        // IQ2_XXS: 66 bytes per 256-element super-block.
        let approx_bytes_per_expert = elements_per_expert / 256 * 66;
        let budget = approx_bytes_per_expert * 4; // room for ~4 experts at once

        let mut reader = std::fs::File::open(&path).expect("reopen for cache reads");
        let mut cache = ByteQuotaCache::new(budget);

        let started = std::time::Instant::now();
        let mut mismatches = 0usize;
        // 20 distinct experts over 3 passes with room for only 4, so most
        // accesses past the first pass are real refetches.
        for _pass in 0..3 {
            for expert in 0..20usize {
                let cached = cache
                    .get_or_read(&mut reader, &gguf, tensor, expert, total_file_len)
                    .expect("cache read");

                let mut direct_reader = std::fs::File::open(&path).expect("reopen for direct read");
                let (direct, _) = read_expert_slice_raw(
                    &mut direct_reader,
                    &gguf,
                    tensor,
                    expert,
                    total_file_len,
                )
                .expect("direct read");

                if cached != direct {
                    mismatches += 1;
                }
            }
        }
        let elapsed = started.elapsed();

        println!(
            "tight-quota dry run: {} hits, {} misses, {} resident bytes (budget {}), \
             {mismatches} mismatches, {:.1}ms total ({:.3}ms/access over 60 accesses)",
            cache.hits,
            cache.misses,
            cache.resident_bytes(),
            budget,
            elapsed.as_secs_f64() * 1000.0,
            elapsed.as_secs_f64() * 1000.0 / 60.0,
        );

        assert_eq!(
            mismatches, 0,
            "every refetched expert must match a direct read exactly"
        );
        assert!(
            cache.misses > 20,
            "a budget for ~4 experts over 3 passes of 20 distinct experts must force real \
             refetches beyond the first pass, got {} misses",
            cache.misses
        );
    }
}
