//! RAM-to-GPU cache of routed-expert [`DeviceHandle`]s.
//!
//! The tier above `inkwell_gguf::ByteQuotaCache` (disk-to-RAM), and keyed by
//! the same architecture-agnostic `inkwell_gguf::ExpertKey` — `(tensor name,
//! expert index)` — so any model with expert-packed GGUF tensors can use it
//! unchanged. Without it, every routed expert is re-uploaded on every token
//! even when its bytes are already in RAM.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use inkwell_gguf::{ExpertKey, GgmlType};

use crate::GpuBytes;
use crate::backend::{BackendError, ComputeBackend, DeviceHandle};

/// LFRU eviction order: `(class, heat, recency, key)`, coldest first.
/// [`residency class`](ExpertGpuCache::mark_resident) is primary, frequency
/// next, recency breaks ties, and the key makes the tuple unique so a
/// `BTreeSet` can index it.
type ExpertEvictionRank = (u8, u32, u32, ExpertKey);

/// Eviction class of an entry the caller has said nothing about: evicted
/// before anything the caller declared resident.
const CLASS_STREAMING: u8 = 0;
/// Eviction class of a key passed to [`ExpertGpuCache::mark_resident`].
const CLASS_RESIDENT: u8 = 1;

/// A `Send + Sync` mirror of which keys an [`ExpertGpuCache`] currently
/// holds, for readers that are not on the thread that owns the cache.
///
/// The cache itself is single-threaded by construction — its handles are
/// device objects and every mutating call takes `&mut self` — but a
/// *speculative* reader running on a worker thread still has to answer one
/// question about it: "is this expert already on the device?", which is the
/// difference between a useful prefetch and disk bandwidth spent on a buffer
/// that is already there. This is that one question, and nothing else: no
/// handles, no heat, no recency, no way to insert or evict.
///
/// Maintained by the cache at the three points where residency actually
/// changes (insert, eviction, `free_all`), so it cannot drift: an over-claim
/// would silently stop prefetching an expert forever, an under-claim would
/// re-read one that is already resident.
#[derive(Debug, Default)]
pub struct ResidencyView {
    keys: Mutex<HashSet<ExpertKey>>,
}

impl ResidencyView {
    /// Whether `key` was GPU-resident as of the last cache mutation.
    ///
    /// # Panics
    ///
    /// Panics if another thread panicked while holding the short lock.
    #[must_use]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.keys
            .lock()
            .expect("residency view poisoned")
            .contains(key)
    }

    fn insert(&self, key: &ExpertKey) {
        self.keys
            .lock()
            .expect("residency view poisoned")
            .insert(key.clone());
    }

    fn remove(&self, key: &ExpertKey) {
        self.keys
            .lock()
            .expect("residency view poisoned")
            .remove(key);
    }

    fn clear(&self) {
        self.keys.lock().expect("residency view poisoned").clear();
    }
}

/// A GPU-resident expert cache under a fixed byte budget, evicting by LFRU.
///
/// Handles resolved by [`Self::get`] or [`Self::insert`] are pinned against
/// eviction until [`Self::unpin_all`]; call that once the caller is done
/// with every handle from the current batch.
pub struct ExpertGpuCache {
    handles: HashMap<ExpertKey, DeviceHandle>,
    sizes: HashMap<ExpertKey, usize>,
    heat: HashMap<ExpertKey, u32>,
    last: HashMap<ExpertKey, u32>,
    /// Selection counts that survive eviction: incremented on every
    /// [`Self::get`], hit or miss, and never removed with the entry.
    ///
    /// Counting only resident hits would trap an expert that is selected
    /// constantly but evicted before its second hit — it would re-enter at
    /// heat 1 forever and always be the next victim. Bounded by the model's
    /// total expert tensor count and decayed by [`Self::on_token`].
    selection_heat: HashMap<ExpertKey, u32>,
    /// [`Self::on_token`] calls since the last decay halving.
    tokens_since_decay: u32,
    /// Sorted only for currently unpinned entries. Pinned entries are
    /// intentionally absent while their handles may be in flight.
    eviction_index: BTreeSet<ExpertEvictionRank>,
    eviction_ranks: HashMap<ExpertKey, ExpertEvictionRank>,
    /// Keys resolved during the current caller batch, exempt from eviction
    /// until [`Self::unpin_all`].
    ///
    /// Without this, two entries with identical `(heat, last)` are
    /// indistinguishable to LFRU, so a just-inserted handle can be freed
    /// mid-batch before the caller ever dispatches against it. A per-batch
    /// set suffices because callers are synchronous.
    pinned: HashSet<ExpertKey>,
    /// Keys the caller declared permanently needed; see
    /// [`Self::mark_resident`]. Membership is the primary eviction key, so
    /// no entry in here is freed while any streaming entry is still
    /// evictable.
    resident: HashSet<ExpertKey>,
    clock: u32,
    budget_bytes: usize,
    resident_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    /// Cumulative eviction count and wall time spent evicting — the
    /// coldest-entry lookup plus `backend.free()`, not the upload that
    /// triggered it. Callers read these plain fields and record them through
    /// their own telemetry.
    pub evictions: u64,
    pub evict_duration: std::time::Duration,
    /// Created on the first [`Self::residency_view`] and kept in step from
    /// then on; [`None`] costs the cache one `Option` check per mutation.
    residency: Option<Arc<ResidencyView>>,
    /// TEMPORARY diagnosis instrument (branch `experiment/ngram-speculative`):
    /// what was resident when [`Self::begin_forward_probe`] was called, so a
    /// miss can be classified as *evicted since* (thrash) or *never there*
    /// (capacity). [`None`] — the default — costs one `Option` check per
    /// [`Self::get`].
    probe: Option<ForwardProbe>,
}

/// TEMPORARY diagnosis instrument; see [`ExpertGpuCache::begin_forward_probe`].
#[derive(Debug, Default, Clone)]
pub struct ForwardProbe {
    /// Keys resident when the probe was armed.
    at_start: HashSet<ExpertKey>,
    /// Distinct keys asked for since.
    pub demanded: HashSet<ExpertKey>,
    pub hits: u64,
    /// Misses on a key that *was* resident when the probe was armed: the
    /// forward's own inserts threw it out.
    pub miss_evicted_since_start: u64,
    /// Misses on a key that was not resident at the start either.
    pub miss_never_present: u64,
    /// Evictions since the probe was armed, and their bytes.
    pub evictions: u64,
    pub evicted_bytes: usize,
    /// Of those, the ones that had been resident at the start.
    pub evicted_from_start_set: u64,
    /// Every key that missed, in order, so the caller can classify them by
    /// tensor name (routed expert vs declared-resident block).
    pub missed: Vec<ExpertKey>,
    /// Every key that was evicted, in order.
    pub evicted: Vec<ExpertKey>,
}

impl ExpertGpuCache {
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            handles: HashMap::new(),
            sizes: HashMap::new(),
            heat: HashMap::new(),
            last: HashMap::new(),
            selection_heat: HashMap::new(),
            tokens_since_decay: 0,
            eviction_index: BTreeSet::new(),
            eviction_ranks: HashMap::new(),
            pinned: HashSet::new(),
            resident: HashSet::new(),
            clock: 0,
            budget_bytes,
            resident_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            evict_duration: std::time::Duration::ZERO,
            residency: None,
            probe: None,
        }
    }

    /// TEMPORARY diagnosis instrument (branch `experiment/ngram-speculative`).
    /// Snapshots what is resident right now and starts counting, so the
    /// misses of the next forward can be split into *was here and got
    /// evicted* (thrash the forward inflicts on itself) and *was never here*
    /// (the working set simply does not fit).
    pub fn begin_forward_probe(&mut self) {
        self.probe = Some(ForwardProbe {
            at_start: self.handles.keys().cloned().collect(),
            ..ForwardProbe::default()
        });
    }

    /// The counters [`Self::begin_forward_probe`] armed, if any.
    #[must_use]
    pub fn forward_probe(&self) -> Option<&ForwardProbe> {
        self.probe.as_ref()
    }

    /// A shareable, read-only view of which keys this cache holds, for a
    /// speculative reader running off this thread. See [`ResidencyView`].
    ///
    /// The first call seeds the view from what is resident right now and
    /// attaches it; later calls hand out another handle to the same view.
    pub fn residency_view(&mut self) -> Arc<ResidencyView> {
        let view = self.residency.get_or_insert_with(|| {
            let view = Arc::new(ResidencyView::default());
            for key in self.handles.keys() {
                view.insert(key);
            }
            view
        });
        Arc::clone(view)
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[must_use]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Changes the byte budget at runtime, freeing GPU-resident handles
    /// immediately if the new budget is below current residency (entries
    /// pinned by an in-flight batch are exempt until [`Self::unpin_all`]).
    /// Raising the budget is a no-op beyond the assignment: growth only
    /// happens lazily on future inserts.
    ///
    /// # Errors
    ///
    /// Whatever `backend.free` returns while evicting.
    pub fn set_budget_bytes<B: ComputeBackend>(
        &mut self,
        new_budget: usize,
        backend: &mut B,
    ) -> Result<(), BackendError> {
        self.budget_bytes = new_budget;
        self.evict_to_budget(backend)
    }

    /// Whether `key` is GPU-resident, without [`Self::get`]'s heat and pin
    /// side effects. For observers such as a prefetcher, which must not
    /// perturb the ranking they are reading.
    #[must_use]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.handles.contains_key(key)
    }

    /// Writes the current selection counts as a `name\tindex\tcount` TSV,
    /// for [`Self::load_heat_file`] to replay into a later session.
    ///
    /// # Errors
    ///
    /// Any `std::fs::write` error.
    pub fn save_heat_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = String::new();
        for ((name, index), count) in &self.selection_heat {
            out.push_str(name);
            out.push('\t');
            out.push_str(&index.to_string());
            out.push('\t');
            out.push_str(&count.to_string());
            out.push('\n');
        }
        std::fs::write(path, out)
    }

    /// Reads a [`Self::save_heat_file`] TSV back, hottest first.
    ///
    /// Malformed lines are skipped rather than failing the load: the file is
    /// a cache hint, never a source of truth.
    ///
    /// # Errors
    ///
    /// Any `std::fs::read_to_string` error, including a missing file, which
    /// callers should treat as "no warm start available".
    pub fn load_heat_file(path: &std::path::Path) -> std::io::Result<Vec<(ExpertKey, u32)>> {
        let text = std::fs::read_to_string(path)?;
        let mut entries: Vec<(ExpertKey, u32)> = text
            .lines()
            .filter_map(|line| {
                let mut parts = line.split('\t');
                let name = parts.next()?.to_string();
                let index: usize = parts.next()?.parse().ok()?;
                let count: u32 = parts.next()?.parse().ok()?;
                Some(((name, index), count))
            })
            .collect();
        entries.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        Ok(entries)
    }

    /// Seeds the selection history from a prior session's counts, uploading
    /// nothing.
    ///
    /// The counts alone make a historically-hot expert enter the eviction
    /// order near the top on its first [`Self::get`], so warm-up keeps what
    /// matters instead of thrashing.
    pub fn seed_selection_heat(&mut self, entries: &[(ExpertKey, u32)]) {
        for (key, count) in entries {
            self.selection_heat.insert(key.clone(), *count);
        }
    }

    /// Declares `keys` permanently needed, so LFRU never chooses one of them
    /// over a streaming entry.
    ///
    /// LFRU alone cannot express this. A weight used on *every* token and a
    /// routed expert used *once* both enter at heat 1, and the routed slices
    /// arriving each token outnumber the permanent ones, so on a budget with
    /// little headroom the permanent block is continuously evicted and
    /// re-read — measured on Inkling at 207 re-reads, 1.63 GiB and 23.6% of
    /// a decode token, while the traffic that displaced it was distinct
    /// experts that would never be hit again.
    ///
    /// The declaration is caller-side on purpose: only the model knows which
    /// of its tensors are structural and which are streamed. It is a
    /// *preference*, not a pin — a resident entry is still freed if the
    /// budget cannot be met any other way, so the byte budget keeps bounding
    /// residency exactly as before. Callers whose whole working set streams
    /// never call this and are unaffected.
    ///
    /// Safe to call before anything is inserted, and repeatedly: entries
    /// already indexed are re-ranked.
    pub fn mark_resident(&mut self, keys: impl IntoIterator<Item = ExpertKey>) {
        for key in keys {
            if self.resident.insert(key.clone()) && self.eviction_ranks.contains_key(&key) {
                self.remove_eviction_rank(&key);
                self.add_eviction_rank(&key);
            }
        }
    }

    /// Bytes currently held by keys passed to [`Self::mark_resident`], and
    /// how many such entries are resident. For a caller checking that its
    /// declared block actually fits the budget.
    #[must_use]
    pub fn resident_class_bytes(&self) -> (usize, usize) {
        let mut bytes = 0usize;
        let mut count = 0usize;
        for key in &self.resident {
            if let Some(size) = self.sizes.get(key) {
                bytes += size;
                count += 1;
            }
        }
        (bytes, count)
    }

    /// Returns `key`'s handle if GPU-resident, bumping its LFRU heat and
    /// recency and pinning it until [`Self::unpin_all`].
    ///
    /// `None` on a miss: the caller reads the bytes itself and follows with
    /// [`Self::insert`]. Counts as a selection either way.
    pub fn get(&mut self, key: &ExpertKey) -> Option<DeviceHandle> {
        self.clock += 1;
        let selections = {
            let entry = self.selection_heat.entry(key.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
            *entry
        };
        let hit = self.handles.contains_key(key);
        if let Some(probe) = &mut self.probe {
            probe.demanded.insert(key.clone());
            if hit {
                probe.hits += 1;
            } else {
                probe.missed.push(key.clone());
                if probe.at_start.contains(key) {
                    probe.miss_evicted_since_start += 1;
                } else {
                    probe.miss_never_present += 1;
                }
            }
        }
        if let Some(&handle) = self.handles.get(key) {
            self.remove_eviction_rank(key);
            self.hits += 1;
            self.heat.insert(key.clone(), selections);
            self.last.insert(key.clone(), self.clock);
            self.pinned.insert(key.clone());
            return Some(handle);
        }
        self.misses += 1;
        None
    }

    /// Halves every selection count, once per 16 calls, and rebuilds the
    /// eviction order from the decayed values.
    ///
    /// Call once per decoded token. The decay turns lifetime counts into a
    /// recency-weighted frequency, so early-session hot experts cannot hold
    /// their slots forever; the 1-in-16 rate keeps the
    /// `O(resident · log resident)` rebuild off the per-token path.
    pub fn on_token(&mut self) {
        self.tokens_since_decay += 1;
        if self.tokens_since_decay < 16 {
            return;
        }
        self.tokens_since_decay = 0;
        self.selection_heat.retain(|_, count| {
            *count >>= 1;
            *count > 0
        });
        let indexed: Vec<ExpertKey> = self.eviction_ranks.keys().cloned().collect();
        for key in indexed {
            self.remove_eviction_rank(&key);
            self.heat.insert(
                key.clone(),
                self.selection_heat.get(&key).copied().unwrap_or(0),
            );
            self.add_eviction_rank(&key);
        }
    }

    /// Uploads `raw` — still-quantized expert weight bytes — and caches the
    /// resulting handle under `key`, pinned like a [`Self::get`] hit.
    ///
    /// Evicts the coldest unpinned entries if this pushes past
    /// `budget_bytes`. An entry larger than the whole budget is cached
    /// anyway and evicted on a later insert.
    ///
    /// # Errors
    ///
    /// Returns whatever `ComputeBackend::upload_quantized`/`free` return.
    pub fn insert<B: ComputeBackend>(
        &mut self,
        backend: &mut B,
        key: &ExpertKey,
        ggml_type: GgmlType,
        raw: &[u8],
        element_count: u64,
    ) -> Result<DeviceHandle, BackendError> {
        self.insert_bytes(
            backend,
            key,
            ggml_type,
            &Arc::new(GpuBytes::from_slice(raw)),
            element_count,
        )
    }

    /// [`Self::insert`] over already page-aligned shared storage, without
    /// copying it.
    ///
    /// The caller may keep the same `Arc` in a RAM cache; this cache holds
    /// its own clone until the entry is evicted.
    ///
    /// # Errors
    ///
    /// Returns whatever `ComputeBackend::upload_quantized`/`free` return.
    pub fn insert_bytes<B: ComputeBackend>(
        &mut self,
        backend: &mut B,
        key: &ExpertKey,
        ggml_type: GgmlType,
        gpu_bytes: &Arc<GpuBytes>,
        element_count: u64,
    ) -> Result<DeviceHandle, BackendError> {
        let handle = backend.upload_quantized(ggml_type, Arc::clone(gpu_bytes), element_count)?;
        // What the *device* now holds, which is not always what we handed
        // it: a backend with no fused kernel for `ggml_type` dequantizes on
        // the way in and keeps ~4x this many bytes. Counting the input
        // length there would let residency drift arbitrarily far above the
        // budget while the cache reported itself inside it. `None` means the
        // backend has no better answer, so the input length stands.
        let device_len = backend.device_bytes(handle).unwrap_or(gpu_bytes.len());
        // Re-inserting an already-resident key is allowed: drop its stale
        // rank before heat/last are overwritten below.
        self.remove_eviction_rank(key);
        self.resident_bytes += device_len;
        self.handles.insert(key.clone(), handle);
        if let Some(view) = &self.residency {
            view.insert(key);
        }
        self.sizes.insert(key.clone(), device_len);
        // Seed the rank from the accumulated selection count so an evicted
        // expert re-enters with its history intact. `get` already counted
        // the normal miss-then-insert flow, so this only fills in the count
        // for an insert with no preceding `get`.
        let selections = *self.selection_heat.entry(key.clone()).or_insert(1);
        self.heat.insert(key.clone(), selections);
        self.last.insert(key.clone(), self.clock);
        self.pinned.insert(key.clone());
        self.evict_to_budget(backend)?;
        Ok(handle)
    }

    /// Makes every key pinned by [`Self::get`] or [`Self::insert`] evictable
    /// again. Call once the caller has finished with every handle it
    /// resolved this batch.
    ///
    /// Re-indexes only the keys this batch pinned: no other resident key's
    /// `(heat, last)` can have changed while the pinned set was nonempty, so
    /// their existing index entries are still correct. Rebuilding the whole
    /// index here instead would make every batch
    /// `O(resident · log resident)`.
    pub fn unpin_all(&mut self) {
        for key in self.pinned.drain().collect::<Vec<_>>() {
            if self.handles.contains_key(&key) {
                self.add_eviction_rank(&key);
            }
        }
    }

    /// Up to `limit` currently-resident expert indices for `tensor_name`,
    /// ranked by descending LFRU heat.
    ///
    /// Ties break arbitrarily: this is a candidate set for a predictor, not
    /// a routing decision. Pass any one of a layer's expert tensor names —
    /// an expert's gate/up/down heat move together, since they are always
    /// resolved as a unit.
    #[must_use]
    pub fn hottest_for_tensor(&self, tensor_name: &str, limit: usize) -> Vec<u32> {
        let mut candidates: Vec<(u32, u32)> = self
            .heat
            .iter()
            .filter(|(key, _)| key.0 == tensor_name)
            .map(|(key, &heat)| (heat, u32::try_from(key.1).unwrap_or(u32::MAX)))
            .collect();
        candidates.sort_unstable_by_key(|&(heat, _)| std::cmp::Reverse(heat));
        candidates.truncate(limit);
        candidates.into_iter().map(|(_, expert)| expert).collect()
    }

    /// Makes room for `incoming` bytes *before* the caller allocates them,
    /// evicting exactly the entries a later
    /// [`Self::insert_bytes`] of that size would have evicted anyway.
    ///
    /// The order matters for peak RSS, not for the steady state. A miss
    /// reads its bytes into a fresh buffer while the cache is still full at
    /// budget, so for the duration of that read the process holds
    /// `budget + incoming` — up to 463 MB extra for Inkling's
    /// `output.weight`, invisible to every accounting. Evicting first makes
    /// the in-flight buffer fit *inside* the budget instead of on top of
    /// it, and costs nothing: the same entries go, a few milliseconds
    /// earlier.
    ///
    /// Entries pinned by the current batch are never evicted, so this is
    /// best-effort — it cannot free what the caller is still using.
    ///
    /// # Errors
    ///
    /// Returns whatever `ComputeBackend::free` returns.
    pub fn reserve_bytes<B: ComputeBackend>(
        &mut self,
        backend: &mut B,
        incoming: usize,
    ) -> Result<(), BackendError> {
        let headroom = self.budget_bytes.saturating_sub(incoming);
        let restore = self.budget_bytes;
        self.budget_bytes = headroom;
        let result = self.evict_to_budget(backend);
        self.budget_bytes = restore;
        result
    }

    fn evict_to_budget<B: ComputeBackend>(&mut self, backend: &mut B) -> Result<(), BackendError> {
        let start = std::time::Instant::now();
        let result = self.evict_to_budget_inner(backend);
        self.evict_duration += start.elapsed();
        result
    }

    fn evict_to_budget_inner<B: ComputeBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<(), BackendError> {
        while self.resident_bytes > self.budget_bytes {
            let Some((_, _, _, coldest)) = self.eviction_index.iter().next().cloned() else {
                // Nothing resident, or everything resident is pinned by the
                // current batch: stay briefly over budget until the next
                // `unpin_all` makes these evictable again.
                break;
            };
            self.remove_eviction_rank(&coldest);
            if let Some(handle) = self.handles.remove(&coldest) {
                backend.free(handle)?;
            }
            if let Some(view) = &self.residency {
                view.remove(&coldest);
            }
            let freed = self.sizes.remove(&coldest);
            if let Some(size) = freed {
                self.resident_bytes -= size;
            }
            if let Some(probe) = &mut self.probe {
                probe.evictions += 1;
                probe.evicted_bytes += freed.unwrap_or(0);
                probe.evicted.push(coldest.clone());
                if probe.at_start.contains(&coldest) {
                    probe.evicted_from_start_set += 1;
                }
            }
            self.heat.remove(&coldest);
            self.last.remove(&coldest);
            self.evictions += 1;
        }
        Ok(())
    }

    fn add_eviction_rank(&mut self, key: &ExpertKey) {
        let class = if self.resident.contains(key) {
            CLASS_RESIDENT
        } else {
            CLASS_STREAMING
        };
        let rank = (class, self.heat[key], self.last[key], key.clone());
        self.eviction_index.insert(rank.clone());
        self.eviction_ranks.insert(key.clone(), rank);
    }

    fn remove_eviction_rank(&mut self, key: &ExpertKey) {
        if let Some(rank) = self.eviction_ranks.remove(key) {
            self.eviction_index.remove(&rank);
        }
    }

    /// Frees every handle this cache still holds and empties it. Never
    /// happens automatically on drop — the backend must outlive the call.
    ///
    /// # Errors
    ///
    /// Returns whatever `ComputeBackend::free` returns.
    pub fn free_all<B: ComputeBackend>(&mut self, backend: &mut B) -> Result<(), BackendError> {
        for &handle in self.handles.values() {
            backend.free(handle)?;
        }
        self.handles.clear();
        if let Some(view) = &self.residency {
            view.clear();
        }
        self.sizes.clear();
        self.eviction_index.clear();
        self.eviction_ranks.clear();
        self.pinned.clear();
        self.resident_bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_f32(base: f32) -> Vec<u8> {
        [base, base + 1.0, base + 2.0, base + 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    /// `get`/`insert` round-trips a handle, and a budget too small for three
    /// entries evicts the coldest. Each `insert`/`get`/`unpin_all` triplet
    /// stands in for one caller batch's pin/use/unpin cycle.
    #[test]
    fn hits_evicts_and_frees() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        assert!(!backend.moe_experts_fused_eligible_format(
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xxs,
            GgmlType::Iq3Xxs,
        ));
        // 4 f32 elements = 16 bytes/entry; a 32-byte budget evicts exactly
        // one entry on the third distinct key.
        let mut cache = ExpertGpuCache::new(32);
        let key_a: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 0);
        let key_b: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 1);
        let key_c: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 2);

        assert!(cache.get(&key_a).is_none(), "cold cache must miss");
        let handle_a = cache
            .insert(&mut backend, &key_a, GgmlType::F32, &raw_f32(1.0), 4)
            .expect("insert A should succeed");
        cache.unpin_all();
        assert_eq!(cache.eviction_index.len(), 1);

        cache
            .insert(&mut backend, &key_b, GgmlType::F32, &raw_f32(5.0), 4)
            .expect("insert B should succeed");
        cache.unpin_all();
        assert_eq!(cache.eviction_index.len(), 2);
        assert_eq!(
            cache.resident_bytes(),
            32,
            "A+B fit exactly at budget, no eviction yet"
        );

        // Touch A to bump its heat above B's before C pushes over budget:
        // B is then the coldest unpinned entry, C being pinned by its own
        // insert.
        assert_eq!(cache.get(&key_a), Some(handle_a));
        cache.unpin_all();

        cache
            .insert(&mut backend, &key_c, GgmlType::F32, &raw_f32(9.0), 4)
            .expect("insert C should succeed");
        assert_eq!(cache.eviction_index.len(), 1);

        assert!(
            cache.resident_bytes() <= 32,
            "eviction should have brought resident bytes back under budget, got {}",
            cache.resident_bytes()
        );
        assert_eq!(
            cache.get(&key_a),
            Some(handle_a),
            "hotter A must survive eviction"
        );
        assert!(
            cache.get(&key_b).is_none(),
            "colder B (never re-touched after its own insert) must be evicted"
        );
        cache.unpin_all();

        cache
            .free_all(&mut backend)
            .expect("free_all should succeed");
        assert_eq!(
            cache.resident_bytes(),
            0,
            "free_all must clear all resident bytes"
        );
    }

    /// The residency mirror is only useful if it cannot drift: an
    /// over-claim would silently stop a background prefetcher from ever
    /// warming an expert again, an under-claim would have it re-read one
    /// that is already on the device. So every place residency changes —
    /// insert, eviction, `free_all` — must move the mirror with it.
    #[test]
    fn the_residency_view_tracks_inserts_evictions_and_free_all() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        // 16 bytes an entry, so a 16-byte budget holds exactly one.
        let mut cache = ExpertGpuCache::new(16);
        let key_a: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 0);
        let key_b: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 1);

        cache
            .insert(&mut backend, &key_a, GgmlType::F32, &raw_f32(1.0), 4)
            .expect("insert A");
        cache.unpin_all();

        // Taken *after* A is resident: a view must start from what the
        // cache holds now, not from empty.
        let view = cache.residency_view();
        assert!(view.contains(&key_a), "seeded from current residency");
        assert!(!view.contains(&key_b));

        cache
            .insert(&mut backend, &key_b, GgmlType::F32, &raw_f32(5.0), 4)
            .expect("insert B evicts A");
        assert!(view.contains(&key_b), "an insert enters the view");
        assert!(
            !view.contains(&key_a),
            "an evicted entry leaves it — the cache no longer has it"
        );
        assert_eq!(cache.contains(&key_a), view.contains(&key_a));
        assert_eq!(cache.contains(&key_b), view.contains(&key_b));

        cache.unpin_all();
        cache.free_all(&mut backend).expect("free_all");
        assert!(!view.contains(&key_b), "free_all empties the view");
    }

    /// A backend that expands a format on upload must be charged what it
    /// actually holds, not what it was handed.""
    ///
    /// This is the accounting hole K1 closed: `Q8_0` had no fused Metal
    /// kernel, so `upload_quantized` dequantized it and the device held ~4x
    /// the packed length the cache counted. With 42 `attn_r` matrices that
    /// was ~308 MB of residency the budget could not see, on a machine
    /// where exceeding it means a memory-pressure kill.
    #[test]
    fn residency_follows_the_backend_not_the_input_length() {
        use crate::backend::AlignSpec;

        /// Reports 4 bytes per input byte for every handle, standing in for
        /// a backend with no fused kernel for the format.
        struct ExpandingBackend {
            next: u64,
            device_len: HashMap<u64, usize>,
        }
        impl ComputeBackend for ExpandingBackend {
            fn name(&self) -> &'static str {
                "expanding"
            }
            fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                self.device_len.insert(h.0, weights.len() * 4);
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn device_bytes(&self, handle: DeviceHandle) -> Option<usize> {
                self.device_len.get(&handle.0).copied()
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = ExpandingBackend {
            next: 0,
            device_len: HashMap::new(),
        };
        // One real `Q8_0` block: 34 packed bytes carrying 32 elements, so a
        // backend that dequantizes holds 128 bytes for it. A budget of 160
        // therefore admits one entry, not four.
        let mut packed = vec![0u8; 34];
        packed[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let mut cache = ExpertGpuCache::new(160);
        let key_a: ExpertKey = ("blk.0.attn_r.weight".to_string(), 0);
        let key_b: ExpertKey = ("blk.0.attn_r.weight".to_string(), 1);

        cache
            .insert(&mut backend, &key_a, GgmlType::Q8_0, &packed, 32)
            .expect("insert A");
        assert_eq!(
            cache.resident_bytes(),
            128,
            "the cache must count the backend's f32 expansion, not the 34 packed bytes"
        );
        cache.unpin_all();

        cache
            .insert(&mut backend, &key_b, GgmlType::Q8_0, &packed, 32)
            .expect("insert B");
        assert!(
            cache.resident_bytes() <= 160,
            "residency must stay inside the budget, got {}",
            cache.resident_bytes()
        );
        assert!(
            cache.get(&key_a).is_none(),
            "A must have been evicted to make room, since 2x128 > 160"
        );
    }

    /// `reserve_bytes` must free room for an incoming buffer *before* it
    /// exists, so the read never sits on top of a full cache.
    #[test]
    fn reserve_bytes_frees_room_before_the_allocation() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        let mut cache = ExpertGpuCache::new(32);
        let key_a: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 0);
        let key_b: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 1);
        for key in [&key_a, &key_b] {
            cache
                .insert(&mut backend, key, GgmlType::F32, &raw_f32(1.0), 4)
                .expect("insert");
        }
        cache.unpin_all();
        assert_eq!(cache.resident_bytes(), 32, "full at budget");

        cache
            .reserve_bytes(&mut backend, 16)
            .expect("reserve should succeed");
        assert_eq!(
            cache.resident_bytes(),
            16,
            "16 bytes of room must exist before the caller allocates them"
        );
        // Reserving more than the budget empties what it can, and reserving
        // nothing is a no-op.
        cache
            .reserve_bytes(&mut backend, 0)
            .expect("reserve of zero");
        assert_eq!(cache.resident_bytes(), 16);
        assert_eq!(
            cache.budget_bytes(),
            32,
            "the budget itself must be restored, not consumed"
        );
    }

    /// An expert selected on every token but evicted in between must not
    /// re-enter at the bottom of the eviction order: its accumulated
    /// selection count outranks an entry selected only once. Also checks
    /// that `on_token` halves counts after 16 ticks.
    #[test]
    fn selection_count_survives_eviction_and_decays() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        // Budget of exactly 2 entries (16 bytes each).
        let mut cache = ExpertGpuCache::new(32);
        let hot: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 0);
        let cold: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 1);
        let third: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 2);

        // `hot` selected 5 times as misses: selections must accumulate anyway.
        for _ in 0..5 {
            assert!(cache.get(&hot).is_none());
        }
        // `cold` and `third` resident, one selection each.
        cache
            .insert(&mut backend, &cold, GgmlType::F32, &raw_f32(1.0), 4)
            .expect("insert cold");
        cache.unpin_all();
        cache
            .insert(&mut backend, &third, GgmlType::F32, &raw_f32(2.0), 4)
            .expect("insert third");
        cache.unpin_all();

        // Inserting `hot` (6th selection) goes over budget; its rank must
        // reflect the 5 prior selections, so a single-selection entry is
        // evicted instead.
        assert!(cache.get(&hot).is_none());
        cache
            .insert(&mut backend, &hot, GgmlType::F32, &raw_f32(3.0), 4)
            .expect("insert hot");
        cache.unpin_all();
        assert!(
            cache.get(&hot).is_some(),
            "accumulated selections must keep the frequently-selected expert resident"
        );
        cache.unpin_all();

        let before = *cache.selection_heat.get(&hot).expect("hot has selections");
        for _ in 0..16 {
            cache.on_token();
        }
        let after = cache.selection_heat.get(&hot).copied().unwrap_or(0);
        assert_eq!(
            after,
            before / 2,
            "16 token ticks must halve selection heat"
        );
    }

    /// Warm-start round trip: counts survive save/load, come back hottest
    /// first, and a seeded key enters at its historical rank.
    #[test]
    fn heat_file_round_trips_and_seeds_eviction_rank() {
        let dir = std::env::temp_dir().join("inkwell-heat-file-test");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("heat.tsv");

        let mut source = ExpertGpuCache::new(1024);
        let hot: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 7);
        let cold: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 3);
        for _ in 0..9 {
            source.get(&hot);
        }
        source.get(&cold);
        source.save_heat_file(&path).expect("save");

        let entries = ExpertGpuCache::load_heat_file(&path).expect("load");
        assert_eq!(
            entries.first().map(|(k, c)| (k.clone(), *c)),
            Some((hot.clone(), 9)),
            "hottest key must come back first, with its count"
        );

        let mut fresh = ExpertGpuCache::new(1024);
        fresh.seed_selection_heat(&entries);
        // A seeded key's first get in the new session already carries its 9
        // prior selections plus this one.
        assert!(fresh.get(&hot).is_none(), "seeding uploads nothing");
        assert_eq!(fresh.selection_heat.get(&hot), Some(&10));
        assert_eq!(
            fresh
                .selection_heat
                .get(&("blk.9.ffn_up_exps.weight".to_string(), 0)),
            None,
            "unseen keys stay unknown"
        );

        std::fs::remove_file(&path).ok();
    }

    /// A key declared resident must outrank every streaming key regardless
    /// of heat, and must still be evictable when nothing else is left — the
    /// byte budget stays the bound.
    #[test]
    fn resident_class_outranks_hot_streaming_entries_but_still_yields_to_the_budget() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        // Two 16-byte entries fit; the third evicts one.
        let mut cache = ExpertGpuCache::new(32);
        let permanent: ExpertKey = ("blk.0.attn_q.weight".to_string(), 0);
        let streaming: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 1);
        let incoming: ExpertKey = ("blk.0.ffn_gate_exps.weight".to_string(), 2);

        cache.mark_resident([permanent.clone()]);

        // `permanent` is inserted cold (heat 1); `streaming` is then made
        // much hotter, which under plain LFRU would make `permanent` the
        // victim.
        cache
            .insert(&mut backend, &permanent, GgmlType::F32, &raw_f32(1.0), 4)
            .expect("insert permanent");
        cache.unpin_all();
        for _ in 0..10 {
            cache.get(&streaming);
        }
        cache
            .insert(&mut backend, &streaming, GgmlType::F32, &raw_f32(2.0), 4)
            .expect("insert streaming");
        cache.unpin_all();
        assert_eq!(cache.resident_class_bytes(), (16, 1));

        cache
            .insert(&mut backend, &incoming, GgmlType::F32, &raw_f32(3.0), 4)
            .expect("insert incoming");
        cache.unpin_all();
        assert!(
            cache.contains(&permanent),
            "the declared-resident entry must survive a hotter streaming entry"
        );
        assert!(
            !cache.contains(&streaming),
            "the hot streaming entry is the victim, despite outranking on heat"
        );

        // Nothing streaming left to give: the budget still wins.
        cache.mark_resident([incoming.clone()]);
        let last: ExpertKey = ("blk.0.ffn_up_exps.weight".to_string(), 0);
        cache.mark_resident([last.clone()]);
        cache
            .insert(&mut backend, &last, GgmlType::F32, &raw_f32(4.0), 4)
            .expect("insert last");
        cache.unpin_all();
        assert!(
            cache.resident_bytes() <= 32,
            "residency must stay inside the budget even when every entry is declared resident, got {}",
            cache.resident_bytes()
        );
    }

    #[test]
    fn hottest_for_tensor_ranks_by_heat_and_ignores_other_tensors() {
        use crate::backend::AlignSpec;

        struct FakeBackend {
            next: u64,
        }
        impl ComputeBackend for FakeBackend {
            fn name(&self) -> &'static str {
                "fake"
            }
            fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
                let h = DeviceHandle(self.next);
                self.next += 1;
                Ok(h)
            }
            fn matvec(
                &self,
                _weights: DeviceHandle,
                _input: &[f32],
            ) -> Result<Vec<f32>, BackendError> {
                Ok(vec![])
            }
            fn align_requirements(&self) -> AlignSpec {
                AlignSpec {
                    buffer_bytes: 1,
                    row_bytes: 1,
                }
            }
        }

        let mut backend = FakeBackend { next: 0 };
        let mut cache = ExpertGpuCache::new(usize::MAX);
        let layer0_gate = "blk.0.ffn_gate_exps.weight";
        let layer1_gate = "blk.1.ffn_gate_exps.weight";

        for expert in 0..3u32 {
            #[allow(clippy::cast_precision_loss)] // expert < 3, always exact
            let value = expert as f32;
            cache
                .insert(
                    &mut backend,
                    &(layer0_gate.to_string(), expert as usize),
                    GgmlType::F32,
                    &raw_f32(value),
                    4,
                )
                .expect("insert should succeed");
        }
        cache
            .insert(
                &mut backend,
                &(layer1_gate.to_string(), 0),
                GgmlType::F32,
                &raw_f32(9.0),
                4,
            )
            .expect("insert on the other layer should succeed");
        cache.unpin_all();

        // Touch expert 2 twice more and expert 1 once more: heat 2=3, 1=2, 0=1.
        cache.get(&(layer0_gate.to_string(), 2));
        cache.get(&(layer0_gate.to_string(), 2));
        cache.get(&(layer0_gate.to_string(), 1));
        cache.unpin_all();

        assert_eq!(
            cache.hottest_for_tensor(layer0_gate, 2),
            vec![2, 1],
            "descending heat, limited to 2, layer1's expert must not appear"
        );
        assert_eq!(
            cache.hottest_for_tensor(layer0_gate, 10),
            vec![2, 1, 0],
            "limit larger than resident count returns everything, still ranked"
        );
        assert_eq!(
            cache.hottest_for_tensor("blk.99.ffn_gate_exps.weight", 5),
            Vec::<u32>::new(),
            "unknown tensor name returns empty, not a panic"
        );
    }
}
