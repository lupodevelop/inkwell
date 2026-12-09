//! Thin Metal wrapper: device, shared buffers, pipelines, and dispatch.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType,
    MTLLibrary, MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions,
    MTLResourceUsage, MTLSize,
};

pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type IndirectCommandBuffer = Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>;

struct BufferPoolState {
    free: HashMap<usize, Vec<RawBuffer>>,
    free_bytes: usize,
}

/// Bounded pool of Metal buffers reused across calls, keyed by exact byte
/// length.
///
/// Avoids a `newBufferWithLength` allocation plus zero-fill for the small
/// output and scalar activation buffers that would otherwise be allocated
/// fresh on every dispatch.
pub struct BufferPool {
    state: Mutex<BufferPoolState>,
    budget_bytes: usize,
}

impl BufferPool {
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            state: Mutex::new(BufferPoolState {
                free: HashMap::new(),
                free_bytes: 0,
            }),
            budget_bytes,
        }
    }

    fn take(&self, byte_len: usize) -> Option<RawBuffer> {
        let mut state = self.state.lock().expect("buffer pool mutex poisoned");
        let buf = state.free.get_mut(&byte_len).and_then(Vec::pop);
        if buf.is_some() {
            state.free_bytes -= byte_len;
            if state.free.get(&byte_len).is_some_and(Vec::is_empty) {
                state.free.remove(&byte_len);
            }
        }
        buf
    }

    fn put(&self, byte_len: usize, buf: RawBuffer) {
        let mut state = self.state.lock().expect("buffer pool mutex poisoned");
        if state.free_bytes + byte_len <= self.budget_bytes {
            state.free.entry(byte_len).or_default().push(buf);
            state.free_bytes += byte_len;
        }
    }

    /// Returns `buf` for reuse by a future `Gpu::alloc_pooled`/
    /// `buffer_pooled` call requesting the same byte length. A no-op drop
    /// (not an error) if the pool is already at its byte budget.
    pub fn release<T>(&self, buf: Buffer<T>) {
        let bytes = (buf.len * size_of::<T>()).max(1);
        self.put(bytes, buf.raw);
    }
}

impl Default for BufferPool {
    fn default() -> Self {
        // Activation buffers are small; 64MB is headroom without competing
        // with the much larger expert-weight byte pool for resident memory.
        Self::new(64 * 1024 * 1024)
    }
}

pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Command buffers committed by *this* `Gpu`. The telemetry counter of
    /// the same name is process-wide, which is what a running engine wants
    /// and what a "this call costs one command buffer" assertion must not
    /// use: two backends alive at once would see each other's commits.
    commits: std::sync::atomic::AtomicU64,
    /// Expert-buffer residency set (see
    /// `cb_profile::expert_residency_enabled`). Every zero-copy expert
    /// buffer (`register_no_copy`) is added to this set instead of letting
    /// the driver discover its residency lazily during the next command
    /// buffer's encode/commit — that lazy first touch costs ~104-173 us
    /// per fresh buffer on the encode path, measured on M1 Pro.
    /// Registrations accumulate and are committed once per command buffer
    /// (`residency_dirty` below): committing per registration costs more
    /// than it saves. `None` when disabled — that path never touches this
    /// field.
    residency_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Set whenever `register_no_copy` adds an allocation to
    /// `residency_set` without committing it. `run_inner` checks this once
    /// per command buffer, right before `cb.commit()`, and calls
    /// `residency_set.commit()` exactly once if anything is pending — so a
    /// burst of N expert registrations ahead of one `MoE` dispatch costs one
    /// `commit()` call, not N. `MetalBackend::free` (eviction) still commits
    /// its `removeAllocation` immediately, so the set never grows past the
    /// `ExpertGpuCache` budget between `MoE` dispatches; that immediate
    /// commit also happens to flush any pending adds, which is a harmless
    /// early flush, not a correctness issue. Unused (stays `false`) when
    /// `residency_set` is `None`.
    residency_dirty: std::sync::atomic::AtomicBool,
}

impl Gpu {
    /// Creates a `Gpu` on the system default device, compiling `source` as
    /// its shader library.
    ///
    /// # Panics
    ///
    /// Panics if no Metal device is available or `source` fails to compile.
    #[must_use]
    pub fn new(source: &str) -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
        let queue = device.newCommandQueue().expect("no command queue");
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .unwrap_or_else(|e| panic!("kernel compile failed: {e}"));
        let residency_set = cb_profile::expert_residency_enabled().then(|| {
            let desc = MTLResidencySetDescriptor::new();
            desc.setLabel(Some(&NSString::from_str("inkwell-expert-buffers")));
            let set = device
                .newResidencySetWithDescriptor_error(&desc)
                .expect("newResidencySetWithDescriptor failed");
            // Keeps the set resident across every command buffer this `Gpu`
            // submits, so adding/removing allocations (`register_no_copy`,
            // `forget_expert_buffer`) is the only per-buffer cost — no
            // additional per-command-buffer `useResidencySet` call needed.
            queue.addResidencySet(&set);
            set
        });
        Self {
            device,
            queue,
            library,
            commits: std::sync::atomic::AtomicU64::new(0),
            residency_set,
            residency_dirty: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Command buffers this `Gpu` has committed. Unlike the process-wide
    /// telemetry counter, this is safe to take a delta across in a test
    /// that runs beside other tests.
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn commits(&self) -> u64 {
        self.commits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Builds a compute pipeline state for kernel function `name`.
    ///
    /// # Panics
    ///
    /// Panics if `name` isn't a kernel function in the compiled library.
    #[must_use]
    pub fn pipeline(&self, name: &str) -> Pipeline {
        let f = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .unwrap_or_else(|| panic!("kernel `{name}` not found"));
        self.device
            .newComputePipelineStateWithFunction_error(&f)
            .unwrap_or_else(|e| panic!("pipeline `{name}`: {e}"))
    }

    /// Same as [`Self::pipeline`], but built with
    /// `supportIndirectCommandBuffers` set.
    ///
    /// Metal rejects binding a pipeline into an indirect compute command
    /// unless it was created this way. Such a pipeline still works in a
    /// normal encoder.
    ///
    /// # Panics
    ///
    /// Panics if `name` isn't a kernel function in the compiled library, or
    /// if pipeline creation fails.
    #[must_use]
    pub fn pipeline_icb(&self, name: &str) -> Pipeline {
        let f = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .unwrap_or_else(|| panic!("kernel `{name}` not found"));
        let desc = MTLComputePipelineDescriptor::new();
        desc.setComputeFunction(Some(&f));
        desc.setSupportIndirectCommandBuffers(true);
        self.device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::empty(),
                None,
            )
            .unwrap_or_else(|e| panic!("ICB-capable pipeline `{name}`: {e}"))
    }

    /// Allocates a reusable [`IndirectCommandBuffer`] with room for
    /// `max_commands` compute commands.
    ///
    /// `inheritBuffers`/`inheritPipelineState` are left `false`: every
    /// command must set its own pipeline state and buffer bindings before
    /// being (re-)executed.
    ///
    /// # Panics
    ///
    /// Panics if the device can't allocate the indirect command buffer.
    #[must_use]
    pub fn new_indirect_command_buffer(&self, max_commands: usize) -> IndirectCommandBuffer {
        let desc = MTLIndirectCommandBufferDescriptor::new();
        desc.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        desc.setInheritBuffers(false);
        desc.setInheritPipelineState(false);
        desc.setMaxKernelBufferBindCount(5);
        unsafe {
            self.device
                .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                    &desc,
                    max_commands,
                    MTLResourceOptions::StorageModeShared,
                )
        }
        .expect("indirect command buffer allocation failed")
    }

    /// Executes commands `[0, count)` of `icb` in one command buffer and one
    /// `waitUntilCompleted`. CPU cost is independent of `count`, since each
    /// command's pipeline state, bindings, and dispatch geometry were already
    /// recorded into the ICB.
    ///
    /// `resources` must list every buffer any command in `icb` binds. Unlike
    /// a normal encoder's `setBuffer:offset:atIndex:`, a buffer bound only
    /// through an indirect command's `setKernelBuffer:offset:atIndex:` is not
    /// automatically made resident; without the `useResource:usage:` calls
    /// this method makes, kernels silently read and write stale memory
    /// instead of the bound buffers.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer doesn't complete successfully (via
    /// [`Self::run`]).
    pub fn execute_indirect(
        &self,
        icb: &IndirectCommandBuffer,
        count: usize,
        resources: &[&ProtocolObject<dyn MTLBuffer>],
    ) {
        self.run(|enc| {
            for &r in resources {
                let resource = ProtocolObject::from_ref(r);
                enc.useResource_usage(resource, MTLResourceUsage::Read | MTLResourceUsage::Write);
            }
            unsafe {
                enc.executeCommandsInBuffer_withRange(icb, NSRange::new(0, count));
            }
        });
    }

    #[must_use]
    pub fn buffer<T: Copy>(&self, data: &[T]) -> Buffer<T> {
        let buf = self.alloc(data.len());
        buf.as_slice_mut().copy_from_slice(data);
        buf
    }

    /// Same as [`Self::alloc`], but takes a matching-byte-length buffer from
    /// `pool` when one is free.
    ///
    /// Skips the zero-fill, so it carries [`Self::alloc_uninit`]'s contract:
    /// the caller must overwrite every byte before reading.
    #[must_use]
    pub fn alloc_pooled<T: Copy>(&self, pool: &BufferPool, len: usize) -> Buffer<T> {
        let bytes = (len * size_of::<T>()).max(1);
        if let Some(raw) = pool.take(bytes) {
            return Buffer {
                raw,
                len,
                _marker: std::marker::PhantomData,
            };
        }
        self.alloc_uninit(len)
    }

    /// Same as [`Self::buffer`], pooled — see [`Self::alloc_pooled`].
    #[must_use]
    pub fn buffer_pooled<T: Copy>(&self, pool: &BufferPool, data: &[T]) -> Buffer<T> {
        let buf = self.alloc_pooled(pool, data.len());
        buf.as_slice_mut().copy_from_slice(data);
        buf
    }

    /// Allocates a zero-filled shared-storage buffer of `len` elements.
    ///
    /// # Panics
    ///
    /// Panics if the Metal allocation itself fails (out of memory).
    #[must_use]
    pub fn alloc<T: Copy>(&self, len: usize) -> Buffer<T> {
        let buf = self.alloc_uninit(len);
        // Metal doesn't guarantee new-buffer contents; zero it so an unwritten
        // read is deterministic instead of whatever the page last held.
        let bytes = (buf.len * size_of::<T>()).max(1);
        unsafe { std::ptr::write_bytes(buf.raw.contents().as_ptr().cast::<u8>(), 0, bytes) };
        buf
    }

    /// Same as [`Self::alloc`], but skips the zero-fill.
    ///
    /// Only safe when the caller immediately overwrites every byte; Metal
    /// does not guarantee the contents of a new buffer.
    ///
    /// # Panics
    ///
    /// Panics if the Metal allocation itself fails (out of memory).
    #[must_use]
    pub fn alloc_uninit<T: Copy>(&self, len: usize) -> Buffer<T> {
        let bytes = (len * size_of::<T>()).max(1);
        let raw = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .expect("buffer alloc failed");
        Buffer {
            raw,
            len,
            _marker: std::marker::PhantomData,
        }
    }

    /// The device's hard per-buffer size cap.
    ///
    /// A [`Self::register_no_copy`] of anything longer fails regardless of
    /// the kind of memory backing it. (llama.cpp splits oversized mmap
    /// windows into overlapping views for exactly this reason, see
    /// `ggml-metal-device.m`.)
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn max_buffer_length(&self) -> usize {
        self.device.maxBufferLength()
    }

    /// Registers `bytes`'s existing page-aligned allocation directly as an
    /// `MTLBuffer`, with no allocation and no copy.
    ///
    /// On Apple Silicon's unified memory this is genuinely zero-copy: the
    /// GPU-visible pointer *is* `bytes.as_ptr()`. `deallocator: None` means
    /// Metal never frees the memory; whatever owns `bytes` does, via
    /// ordinary Rust `Drop`.
    ///
    /// # Panics
    ///
    /// Panics if Metal rejects the registration, which would mean
    /// `bytes.as_ptr()` is not page-aligned or `bytes.padded_len()` is not a
    /// page multiple — both are guaranteed by `GpuBytes`.
    ///
    /// # Safety
    ///
    /// `bytes` must outlive the returned buffer, and outlive every GPU
    /// command that binds it — including commands merely encoded but not yet
    /// executed. Metal cannot enforce this with `deallocator: None`: the
    /// returned `MTLBuffer` becomes a dangling GPU-visible pointer the
    /// instant `bytes`'s allocation is freed.
    #[must_use]
    pub unsafe fn register_no_copy(&self, bytes: &inkwell_core::GpuBytes) -> RawBuffer {
        let ptr = NonNull::new(bytes.as_ptr().cast_mut().cast())
            .expect("GpuBytes's pointer is never null");
        // SAFETY: `ptr` is page-aligned and `bytes.padded_len()` is a page
        // multiple (both guaranteed by `GpuBytes`), which is what
        // `newBufferWithBytesNoCopy` requires. `deallocator: None` means
        // Metal never frees `ptr`; the caller's `bytes` still owns it. The
        // lifetime obligation is this function's own `# Safety` contract,
        // not something the type system enforces.
        let buf = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    bytes.padded_len(),
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .expect("newBufferWithBytesNoCopy failed");
        cb_profile::note_registration(bytes.padded_len());
        if let Some(set) = &self.residency_set {
            // Left uncommitted (Apple's contract for `addAllocation`): the
            // batch of registrations ahead of one MoE dispatch is flushed
            // with a single `commit()` in `run_inner`, not one per buffer
            // (one commit per command buffer, not per registration).
            set.addAllocation(ProtocolObject::from_ref(&*buf));
            self.residency_dirty
                .store(true, std::sync::atomic::Ordering::Release);
        }
        buf
    }

    /// Reverses [`Self::register_no_copy`]'s residency-set membership when
    /// its `MTLBuffer` is evicted (`MetalBackend::free`, `quantized_buffers`
    /// entry removed).
    ///
    /// Without this, the residency set would only grow: every expert-cache
    /// eviction frees the Rust-side `Arc<GpuBytes>` but the residency set
    /// would still hold its own retained reference to the `MTLBuffer`,
    /// keeping it "resident" forever — unbounded resident memory past the
    /// `ExpertGpuCache` budget this must stay inside. Commits immediately
    /// (unlike registration) so the removal — and the budget it protects —
    /// takes effect before the next command buffer, not just before the
    /// next `MoE` dispatch; evictions are comparatively rare next to
    /// registrations, so this does not reintroduce a per-buffer commit
    /// cost. A no-op when the fix is off (`residency_set` is `None`).
    pub fn forget_expert_buffer(&self, buf: &RawBuffer) {
        if let Some(set) = &self.residency_set {
            set.removeAllocation(ProtocolObject::from_ref(&**buf));
            set.commit();
        }
    }

    /// Same as [`Self::register_no_copy`], wrapped into a [`Buffer<u8>`].
    ///
    /// `len` is `bytes`'s unpadded byte count, not `bytes.padded_len()`:
    /// callers derive row counts as `len / row_bytes`, which would be wrong
    /// if the trailing page-alignment padding were counted. The underlying
    /// `MTLBuffer` still covers the full padded allocation, as Metal
    /// requires.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::register_no_copy`]: `bytes` must outlive
    /// the returned `Buffer`.
    #[must_use]
    pub unsafe fn register_no_copy_buffer(&self, bytes: &inkwell_core::GpuBytes) -> Buffer<u8> {
        // SAFETY: forwarded from this function's own `# Safety` contract.
        let raw = unsafe { self.register_no_copy(bytes) };
        Buffer {
            raw,
            len: bytes.as_slice().len(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Encodes `body` in one command buffer, commits, and blocks until done.
    ///
    /// Retries up to `MAX_ATTEMPTS` times on a failed command buffer. macOS
    /// GPU recovery events (`kIOGPUCommandBufferCallbackErrorInnocentVictim`)
    /// discard whatever command buffer is in flight regardless of which one
    /// caused the fault, so a failure here is not necessarily a fault in
    /// `body`.
    ///
    /// **`body` may therefore run more than once.** It is `Fn`, not `FnOnce`,
    /// because a retry re-invokes it against a fresh command buffer; it must
    /// not consume anything by value and must not assume single execution.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer still hasn't completed successfully
    /// after `MAX_ATTEMPTS` attempts.
    pub fn run<F>(&self, body: F)
    where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_timed(body, |_| {}, |_| {});
    }

    /// Same as [`Self::run_labeled`], but encodes into a **concurrent**
    /// compute encoder (`MTLDispatchTypeConcurrent`) when
    /// [`concurrent_encoders_enabled`] is on.
    ///
    /// Dispatches encoded without an intervening [`barrier`] may then execute
    /// in any order and overlap. Only call sites whose dispatches have been
    /// audited for cross-dispatch read/write dependencies may use this; every
    /// dependent stage boundary needs an explicit [`barrier`].
    pub fn run_labeled_concurrent<F>(&self, phase: &str, body: F)
    where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_inner(
            phase,
            body,
            &|_| {},
            &|_| {},
            &|_| {},
            &|_| {},
            preferred_dispatch_type(),
        );
    }

    /// Same as [`Self::run`], but labels the command buffer
    /// `"{phase}#{attempt}"` instead of `"{thread_name}#{attempt}"`, so call
    /// sites can be told apart in a Metal System Trace capture.
    pub fn run_labeled<F>(&self, phase: &str, body: F)
    where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_timed_labeled(phase, body, |_| {}, |_| {});
    }

    /// Same as [`Self::run`], plus `on_encode`/`on_wait` are called with the
    /// microsecond duration of, respectively, the `body`+`endEncoding` phase
    /// and the `commit`+`waitUntilCompleted` phase, on every attempt
    /// (including retries). Separates CPU-side encoding cost from GPU
    /// execution and sync-wait cost per call site.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer still hasn't completed successfully
    /// after `MAX_ATTEMPTS` attempts.
    pub fn run_timed<F>(&self, body: F, on_encode: impl Fn(u64), on_wait: impl Fn(u64))
    where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_timed_labeled("cb", body, on_encode, on_wait);
    }

    /// Same as [`Self::run_timed_labeled`], plus `on_gpu` and `on_sched` are
    /// called with, respectively, the command buffer's GPU-reported
    /// execution time (`GPUEndTime - GPUStartTime`) and its commit-to-start
    /// latency (`GPUStartTime - kernelStartTime`), in microseconds.
    ///
    /// Together these split a blocking wait into the three things it pays
    /// for: execution, queue/driver latency, and whatever synchronisation
    /// overhead is left over.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer still hasn't completed successfully
    /// after the internal attempt limit.
    pub fn run_profiled<F>(
        &self,
        phase: &str,
        body: F,
        on_encode: impl Fn(u64),
        on_wait: impl Fn(u64),
        on_gpu: impl Fn(u64),
        on_sched: impl Fn(u64),
    ) where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_inner(
            phase,
            body,
            &on_encode,
            &on_wait,
            &on_gpu,
            &on_sched,
            MTLDispatchType::Serial,
        );
    }

    /// [`Self::run_profiled`] on a **concurrent** compute encoder when
    /// [`concurrent_encoders_enabled`] is on. Same audit obligation as
    /// [`Self::run_labeled_concurrent`].
    pub fn run_profiled_concurrent<F>(
        &self,
        phase: &str,
        body: F,
        on_encode: impl Fn(u64),
        on_wait: impl Fn(u64),
        on_gpu: impl Fn(u64),
        on_sched: impl Fn(u64),
    ) where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_inner(
            phase,
            body,
            &on_encode,
            &on_wait,
            &on_gpu,
            &on_sched,
            preferred_dispatch_type(),
        );
    }

    /// Same as [`Self::run_timed`], plus [`Self::run_labeled`]'s
    /// phase-named command-buffer label.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer still hasn't completed successfully
    /// after `MAX_ATTEMPTS` attempts.
    pub fn run_timed_labeled<F>(
        &self,
        phase: &str,
        body: F,
        on_encode: impl Fn(u64),
        on_wait: impl Fn(u64),
    ) where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.run_inner(
            phase,
            body,
            &on_encode,
            &on_wait,
            &|_| {},
            &|_| {},
            MTLDispatchType::Serial,
        );
    }

    // One command buffer's whole lifecycle — label, encode, residency
    // flush, commit, wait, retry, timestamp — against one `cb` binding;
    // splitting it would mean handing the command buffer and the sampling
    // clock across function boundaries.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_inner<F>(
        &self,
        phase: &str,
        body: F,
        on_encode: &dyn Fn(u64),
        on_wait: &dyn Fn(u64),
        on_gpu: &dyn Fn(u64),
        on_sched: &dyn Fn(u64),
        dispatch_type: MTLDispatchType,
    ) where
        F: Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        const MAX_ATTEMPTS: u32 = 3;
        for attempt in 1..=MAX_ATTEMPTS {
            inkwell_telemetry::record_gpu_commit();
            self.commits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cb = self.queue.commandBuffer().expect("no command buffer");
            // Under `cargo test` the thread name is the test name, so the
            // generic (phase="cb") label identifies which test was in flight
            // in a GPU crash log. A specific `phase` overrides it.
            let label = if phase == "cb" {
                std::thread::current()
                    .name()
                    .map_or_else(|| format!("cb#{attempt}"), |n| format!("{n}#{attempt}"))
            } else {
                format!("{phase}#{attempt}")
            };
            cb.setLabel(Some(&NSString::from_str(&label)));
            let enc = cb
                .computeCommandEncoderWithDispatchType(dispatch_type)
                .expect("no encoder");
            let encode_start = std::time::Instant::now();
            body(&enc);
            enc.endEncoding();
            let encode_us = u64::try_from(encode_start.elapsed().as_micros()).unwrap_or(u64::MAX);
            on_encode(encode_us);
            let sampling = cb_profile::sampling(phase);
            let wait_start = std::time::Instant::now();
            let t_commit = if sampling {
                cb_profile::now_secs()
            } else {
                0.0
            };
            // Flush every expert buffer registered since the last
            // command buffer with one `commit()` call, right before this
            // one submits. Cheap (`Ordering::Acquire` load) when the
            // residency set is off or nothing new was registered.
            if let Some(set) = &self.residency_set {
                if self
                    .residency_dirty
                    .swap(false, std::sync::atomic::Ordering::AcqRel)
                {
                    set.commit();
                }
            }
            cb.commit();
            let t_committed = if sampling {
                cb_profile::now_secs()
            } else {
                0.0
            };
            match cb_profile::wait_mode() {
                // Busy-poll instead of blocking, so the time between
                // `GPUEndTime` and this call returning contains no OS thread
                // wakeup. Measurement only (`INKWELL_CB_SPIN_WAIT=1`).
                cb_profile::WaitMode::Spin => {
                    while cb.status().0 <= MTLCommandBufferStatus::Scheduled.0 {
                        std::hint::spin_loop();
                    }
                }
                // Spin for at most `cap` seconds, then park. Measurement only
                // (`INKWELL_CB_SPIN_US=<n>`).
                cb_profile::WaitMode::Bounded(cap) => {
                    let deadline = cb_profile::now_secs() + cap;
                    while cb.status().0 <= MTLCommandBufferStatus::Scheduled.0 {
                        if cb_profile::now_secs() >= deadline {
                            cb.waitUntilCompleted();
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
                cb_profile::WaitMode::Block => cb.waitUntilCompleted(),
            }
            let t_return = if sampling {
                cb_profile::now_secs()
            } else {
                0.0
            };
            let wait_us = u64::try_from(wait_start.elapsed().as_micros()).unwrap_or(u64::MAX);
            on_wait(wait_us);
            let status = cb.status();
            if status == MTLCommandBufferStatus::Completed {
                let gpu_us = secs_to_micros(cb.GPUEndTime() - cb.GPUStartTime());
                let sched_us = secs_to_micros(cb.GPUStartTime() - cb.kernelStartTime());
                on_gpu(gpu_us);
                on_sched(sched_us);
                // Attribute this command buffer to whatever forward-pass
                // stage is on the attribution stack. One relaxed load when
                // `INKWELL_ATTRIB` is unset.
                inkwell_telemetry::attrib::add_cb(encode_us, wait_us, gpu_us, sched_us);
                if sampling {
                    cb_profile::record(
                        phase,
                        wait_us,
                        t_commit,
                        t_committed,
                        cb.kernelStartTime(),
                        cb.kernelEndTime(),
                        cb.GPUStartTime(),
                        cb.GPUEndTime(),
                        t_return,
                    );
                }
                return;
            }
            let error = cb.error().map(|e| e.localizedDescription().to_string());
            assert!(
                attempt != MAX_ATTEMPTS,
                "command buffer '{label}' did not complete after {MAX_ATTEMPTS} attempts: status {status:?}, error {error:?}"
            );
            inkwell_telemetry::record_gpu_commit_retry();
            // The command-buffer label is not surfaced in the unified system
            // log for ordinary Metal clients, so log it here.
            eprintln!(
                "warning: Metal command buffer '{label}' failed (status {status:?}, error {error:?}) — \
                 retrying, attempt {attempt}/{MAX_ATTEMPTS}"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    /// Encodes `body`, commits, and returns immediately, unlike
    /// [`Self::run`] which blocks until the command buffer finishes.
    ///
    /// CPU work done between this call and [`PendingCommandBuffer::wait`]
    /// runs concurrently with the GPU. Used to overlap GPU compute on
    /// already-resident experts with CPU-side disk reads of missing ones.
    ///
    /// Unlike [`Self::run`], there is no retry on command-buffer failure:
    /// re-encoding would mean re-running work the caller already assumed
    /// succeeded.
    pub fn submit<F>(&self, body: F) -> PendingCommandBuffer
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.submit_with(body, MTLDispatchType::Serial)
    }

    /// [`Self::submit`] on a **concurrent** compute encoder when
    /// [`concurrent_encoders_enabled`] is on. Same audit obligation as
    /// [`Self::run_labeled_concurrent`].
    pub fn submit_concurrent<F>(&self, body: F) -> PendingCommandBuffer
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.submit_with(body, preferred_dispatch_type())
    }

    fn submit_with<F>(&self, body: F, dispatch_type: MTLDispatchType) -> PendingCommandBuffer
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        inkwell_telemetry::record_gpu_commit();
        self.commits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cb = self.queue.commandBuffer().expect("no command buffer");
        let label = std::thread::current()
            .name()
            .map_or_else(|| "cb-async".to_string(), |n| format!("{n}-async"));
        cb.setLabel(Some(&NSString::from_str(&label)));
        let enc = cb
            .computeCommandEncoderWithDispatchType(dispatch_type)
            .expect("no encoder");
        body(&enc);
        enc.endEncoding();
        cb.commit();
        PendingCommandBuffer { cb, label }
    }
}

/// Converts a `CFTimeInterval` (seconds) to whole microseconds, clamping a
/// negative or non-finite interval to 0. Metal reports 0 for both timestamps
/// on a command buffer it never scheduled, so the difference can be
/// meaningless rather than merely small.
fn secs_to_micros(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    // `as` saturates at u64::MAX for an out-of-range positive float.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let micros = (secs * 1e6) as u64;
    micros
}

/// A command buffer submitted via [`Gpu::submit`] but not yet waited on.
pub struct PendingCommandBuffer {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    label: String,
}

impl PendingCommandBuffer {
    /// Blocks until this command buffer finishes.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer didn't complete successfully.
    pub fn wait(self) {
        self.cb.waitUntilCompleted();
        inkwell_telemetry::record_async_gpu(secs_to_micros(
            self.cb.GPUEndTime() - self.cb.GPUStartTime(),
        ));
        let status = self.cb.status();
        assert!(
            status == MTLCommandBufferStatus::Completed,
            "async command buffer '{}' did not complete: status {status:?}, error {:?}",
            self.label,
            self.cb
                .error()
                .map(|e| e.localizedDescription().to_string())
        );
    }
}

pub struct Buffer<T> {
    pub raw: RawBuffer,
    pub len: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Copy> Buffer<T> {
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.raw.contents().as_ptr().cast::<T>(), self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    #[must_use]
    pub fn as_slice_mut(&self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.raw.contents().as_ptr().cast::<T>(), self.len)
        }
    }
}

pub fn size(w: usize, h: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: 1,
    }
}

pub fn size3(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

/// Whether the audited call sites encode into a concurrent compute encoder
/// (`MTLDispatchTypeConcurrent`) instead of Metal's default serial one.
///
/// Default **off**; `INKWELL_CONCURRENT_ENC=1` opts in. Read once per process.
///
/// The hypothesis this was built to test (K3): decode is GPU-execution-bound
/// on GEMVs whose measured throughput tracks *rows per dispatch*, sitting at
/// 4-15 GB/s where the machine peaks at 26. If the mechanism were occupancy —
/// one small dispatch unable to keep the memory system busy on its own — then
/// letting independent dispatches in the same command buffer overlap should
/// have recovered the gap, which a serial encoder cannot do since it orders
/// every dispatch against the previous one whether or not they share data.
///
/// **Measured zero** (~810ms concurrent vs ~798ms serial per decode step,
/// within noise; correctness unaffected). Occupancy *across* dispatches is
/// refuted as the mechanism — what the curve still supports is physical row
/// width *within* one dispatch. The plumbing stays because it is small and
/// correct, but it defaults off so it cannot confound the next experiment.
#[must_use]
pub fn concurrent_encoders_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("INKWELL_CONCURRENT_ENC").is_ok_and(|v| v == "1"))
}

fn preferred_dispatch_type() -> MTLDispatchType {
    if concurrent_encoders_enabled() {
        MTLDispatchType::Concurrent
    } else {
        MTLDispatchType::Serial
    }
}

/// Orders every dispatch encoded so far in this encoder before every dispatch
/// encoded after it, with their buffer writes visible.
///
/// Required between dependent stages on a concurrent encoder. On a serial
/// encoder Metal accepts and ignores it, so call sites can emit barriers
/// unconditionally and stay correct under either dispatch type.
pub fn barrier(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
}

/// Binds `bufs` at successive indices and dispatches a `threadgroups` grid
/// of `threads`-per-threadgroup.
pub fn dispatch(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &Pipeline,
    bufs: &[&ProtocolObject<dyn MTLBuffer>],
    threadgroups: MTLSize,
    threads: MTLSize,
) {
    enc.setComputePipelineState(pipeline);
    for (i, b) in bufs.iter().enumerate() {
        unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) };
    }
    cb_profile::note_bindings(bufs.len());
    enc.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads);
}

/// Variant of [`dispatch`] that allows a byte offset for each bound buffer.
/// This is useful when a grouped kernel expects one logical input buffer per
/// expert but all inputs are contiguous slices of one device allocation.
pub fn dispatch_with_offsets(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &Pipeline,
    bufs: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
    threadgroups: MTLSize,
    threads: MTLSize,
) {
    enc.setComputePipelineState(pipeline);
    for (i, &(b, offset)) in bufs.iter().enumerate() {
        unsafe { enc.setBuffer_offset_atIndex(Some(b), offset, i) };
    }
    cb_profile::note_bindings(bufs.len());
    enc.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads);
}

/// Per-command-buffer timestamp capture, used to attribute a blocking
/// `commit`+`waitUntilCompleted` wait to its parts.
///
/// The aggregate telemetry splits a wait into `sched`
/// (`GPUStartTime - kernelStartTime`) and `gpu`
/// (`GPUEndTime - GPUStartTime`); on the North-Mini decode benchmark those
/// two only account for ~82% of the host-observed wait. This module stamps
/// the host clock in the *same* domain as Metal's command-buffer timestamps
/// (`mach_absolute_time`, which is what `CFTimeInterval`-valued
/// `GPUStartTime`/`kernelStartTime` are derived from) immediately before
/// `commit()`, immediately after `commit()` returns, and immediately after
/// `waitUntilCompleted()` returns, so the whole wait can be laid out on one
/// timeline and the leftover located.
///
/// Off unless `INKWELL_MOE_CB_PROFILE` is set; adds one atomic load per
/// command buffer when off, and never changes what any kernel computes.
///
/// - `INKWELL_MOE_CB_PROFILE=<n>`: capture `n` command buffers, then dump
///   them to stderr (one `MOECB` TSV line each) and stop.
/// - `INKWELL_MOE_CB_PROFILE_SKIP=<n>`: ignore the first `n` matching
///   command buffers first, so the sample sits mid-run (default 2000).
/// - `INKWELL_MOE_CB_PROFILE_PHASE=<label>`: which `run_profiled` phase to
///   capture (default `moe_fused`).
///
/// Independently, [`wait_mode`] reads `INKWELL_CB_SPIN_WAIT=1` (pure spin)
/// and `INKWELL_CB_SPIN_US=<n>` (spin at most `n` µs, then block); with
/// neither set the wait is the unmodified `waitUntilCompleted()`.
pub mod cb_profile {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    #[repr(C)]
    struct MachTimebase {
        numer: u32,
        denom: u32,
    }

    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut MachTimebase) -> i32;
    }

    /// Seconds-per-`mach_absolute_time`-tick, the same conversion
    /// `CACurrentMediaTime` (and therefore `MTLCommandBuffer`'s timestamps)
    /// applies.
    fn tick_secs() -> f64 {
        static TICK: OnceLock<f64> = OnceLock::new();
        *TICK.get_or_init(|| {
            let mut tb = MachTimebase { numer: 0, denom: 0 };
            // SAFETY: `mach_timebase_info` writes the two `u32` fields of a
            // caller-owned, correctly-sized `mach_timebase_info_data_t`.
            let rc = unsafe { mach_timebase_info(&raw mut tb) };
            assert_eq!(rc, 0, "mach_timebase_info failed");
            f64::from(tb.numer) / f64::from(tb.denom) / 1e9
        })
    }

    /// Host time in the same domain and unit (seconds) as
    /// `MTLCommandBuffer::GPUStartTime` and friends.
    #[must_use]
    pub fn now_secs() -> f64 {
        // SAFETY: `mach_absolute_time` takes no arguments and only reads a
        // monotonic counter.
        let ticks = unsafe { mach_absolute_time() };
        #[allow(clippy::cast_precision_loss)]
        let ticks = ticks as f64;
        ticks * tick_secs()
    }

    struct Cfg {
        limit: usize,
        skip: u64,
        phase: String,
    }

    fn cfg() -> Option<&'static Cfg> {
        static CFG: OnceLock<Option<Cfg>> = OnceLock::new();
        CFG.get_or_init(|| {
            let limit: usize = std::env::var("INKWELL_MOE_CB_PROFILE")
                .ok()?
                .parse()
                .unwrap_or(200);
            Some(Cfg {
                limit,
                skip: std::env::var("INKWELL_MOE_CB_PROFILE_SKIP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2000),
                phase: std::env::var("INKWELL_MOE_CB_PROFILE_PHASE")
                    .unwrap_or_else(|_| "moe_fused".to_string()),
            })
        })
        .as_ref()
    }

    static SEEN: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicBool = AtomicBool::new(false);

    /// Running totals of zero-copy expert-buffer registrations
    /// (`Gpu::register_no_copy`, one per expert tensor read from disk that
    /// was not already GPU-resident). Their per-command-buffer delta is the
    /// H2 tag: how much of this command buffer's referenced memory the
    /// kernel driver is wiring for the GPU for the first time.
    static REG_COUNT: AtomicU64 = AtomicU64::new(0);
    static REG_BYTES: AtomicU64 = AtomicU64::new(0);

    /// Running total of `setBuffer` bindings encoded. Its per-command-buffer
    /// delta separates H2 (cost scales with *first-use* buffers) from H5
    /// (cost scales with *all* bound resources, i.e. dependency/hazard
    /// analysis). One relaxed add per binding, each of which already costs
    /// an `objc_msgSend`.
    static BIND_COUNT: AtomicU64 = AtomicU64::new(0);

    /// Counts `n` encoder buffer bindings.
    pub(super) fn note_bindings(n: usize) {
        BIND_COUNT.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// How `Gpu::run_inner` waits for a command buffer to complete.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum WaitMode {
        /// `waitUntilCompleted()`: park the thread. The product default.
        Block,
        /// Busy-poll `status` until completion, never parking
        /// (`INKWELL_CB_SPIN_WAIT=1`). Isolates OS-thread wakeup latency from
        /// real driver completion work, at the cost of burning a core for the
        /// whole GPU execution.
        Spin,
        /// Busy-poll for at most this many seconds, then fall back to
        /// `waitUntilCompleted()` (`INKWELL_CB_SPIN_US=<n>`). A cap below the
        /// typical wait spins only through the completion tail; a cap above it
        /// is a pure spin with a safety valve.
        Bounded(f64),
    }

    /// The wait mode for this process, resolved once from the environment.
    /// `INKWELL_CB_SPIN_US` wins over `INKWELL_CB_SPIN_WAIT` when both are
    /// set. With no variable set the default is [`WaitMode::Bounded`] at
    /// 1500 µs: blocking waits park the process ~101×/token and let the `SoC`
    /// drop its performance state (+17.9% decode from bounded spin on an
    /// M1 Pro, reproduced across two sessions; 1500 µs sits on the
    /// measured cap plateau at the lowest CPU cost). `INKWELL_CB_SPIN_US=0`
    /// restores plain blocking waits.
    #[must_use]
    pub fn wait_mode() -> WaitMode {
        /// Cap on the measured plateau (1500–5000 µs all equal in tok/s);
        /// the low end burns the least CPU.
        const DEFAULT_SPIN_US: f64 = 1500.0;
        static MODE: OnceLock<WaitMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            if let Some(us) = std::env::var("INKWELL_CB_SPIN_US")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
            {
                return if us > 0.0 {
                    WaitMode::Bounded(us / 1e6)
                } else {
                    WaitMode::Block
                };
            }
            if std::env::var("INKWELL_CB_SPIN_WAIT").is_ok_and(|v| v == "1") {
                return WaitMode::Spin;
            }
            WaitMode::Bounded(DEFAULT_SPIN_US / 1e6)
        })
    }

    /// Whether `Gpu::new` should create the expert-buffer
    /// `MTLResidencySet` and `Gpu::register_no_copy` should add every
    /// freshly registered expert buffer to it. Default ON: tok/s-neutral
    /// but −11.3% user CPU at flat RSS with byte-identical logits
    /// (interleaved A/B on M1 Pro) — an
    /// efficiency/thermal-headroom win. `INKWELL_EXPERT_RESIDENCY=0`
    /// disables it, restoring the driver's lazy per-buffer residency.
    #[must_use]
    pub fn expert_residency_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| !std::env::var("INKWELL_EXPERT_RESIDENCY").is_ok_and(|v| v == "0"))
    }

    /// Counts one zero-copy buffer registration. Two relaxed adds, on a path
    /// that already allocates an `MTLBuffer`.
    pub(super) fn note_registration(padded_len: usize) {
        REG_COUNT.fetch_add(1, Ordering::Relaxed);
        REG_BYTES.fetch_add(padded_len as u64, Ordering::Relaxed);
    }

    fn rows() -> &'static Mutex<Vec<String>> {
        static ROWS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
        ROWS.get_or_init(|| Mutex::new(Vec::new()))
    }

    /// Whether this command buffer should be timestamped. Returns `false`
    /// immediately (one relaxed atomic load) when profiling is off or the
    /// sample is already full.
    #[must_use]
    pub fn sampling(phase: &str) -> bool {
        if DONE.load(Ordering::Relaxed) {
            return false;
        }
        let Some(cfg) = cfg() else {
            DONE.store(true, Ordering::Relaxed);
            return false;
        };
        if phase != cfg.phase {
            return false;
        }
        SEEN.fetch_add(1, Ordering::Relaxed) >= cfg.skip
    }

    /// Records one command buffer's timeline. All arguments are seconds in
    /// the `mach_absolute_time` domain; the Metal ones come straight off the
    /// command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        phase: &str,
        host_wait_us: u64,
        t_commit: f64,
        t_committed: f64,
        kernel_start: f64,
        kernel_end: f64,
        gpu_start: f64,
        gpu_end: f64,
        t_return: f64,
    ) {
        // Registrations since the previous sampled command buffer finished:
        // exactly the fresh (cache-miss) expert tensors this one bound.
        static LAST_COUNT: AtomicU64 = AtomicU64::new(0);
        static LAST_BYTES: AtomicU64 = AtomicU64::new(0);
        static LAST_BINDS: AtomicU64 = AtomicU64::new(0);
        let Some(cfg) = cfg() else { return };
        let reg_count = REG_COUNT.load(Ordering::Relaxed);
        let reg_bytes = REG_BYTES.load(Ordering::Relaxed);
        let d_count = reg_count.wrapping_sub(LAST_COUNT.swap(reg_count, Ordering::Relaxed));
        let d_bytes = reg_bytes.wrapping_sub(LAST_BYTES.swap(reg_bytes, Ordering::Relaxed));
        let binds = BIND_COUNT.load(Ordering::Relaxed);
        let d_binds = binds.wrapping_sub(LAST_BINDS.swap(binds, Ordering::Relaxed));
        let us = |a: f64, b: f64| (b - a) * 1e6;
        let row = format!(
            "MOECB\t{phase}\t{host_wait_us}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{d_count}\t{d_bytes}\t{d_binds}",
            us(t_commit, t_committed),     // commit_call
            us(t_committed, kernel_start), // post_commit_to_kernel_start
            us(kernel_start, kernel_end),  // kernel_span
            us(kernel_end, gpu_start),     // kernel_end_to_gpu_start
            us(gpu_start, gpu_end),        // gpu_exec
            us(gpu_end, t_return),         // gpu_end_to_wait_return
            us(t_commit, t_return),        // total (mach domain)
        );
        let mut rows = rows().lock().expect("cb_profile rows poisoned");
        rows.push(row);
        if rows.len() >= cfg.limit {
            DONE.store(true, Ordering::Relaxed);
            eprintln!(
                "MOECB_HEADER\tphase\thost_wait_us\tcommit_call\tcommit_to_kstart\tkernel_span\tkend_to_gstart\tgpu_exec\tgend_to_return\ttotal\tnew_bufs\tnew_bytes\tbinds"
            );
            for row in rows.drain(..) {
                eprintln!("{row}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell_core::GpuBytes;

    /// `register_no_copy` must share memory, not copy it: the `MTLBuffer`'s
    /// GPU-visible pointer must be the same address as `GpuBytes::as_ptr()`,
    /// and writes through one must be visible through the other.
    #[test]
    #[ignore = "requires a Metal device"]
    fn register_no_copy_shares_the_same_physical_memory_as_gpu_bytes() {
        let gpu = Gpu::new("");
        let original = vec![0xAAu8; 130]; // not a page multiple, real-world shape
        let bytes = GpuBytes::from_slice(&original);

        // SAFETY: `bytes` outlives `raw_buf` — both are local to this
        // function, `raw_buf` is dropped (end of scope) before `bytes` is.
        let raw_buf = unsafe { gpu.register_no_copy(&bytes) };

        let gpu_ptr = raw_buf.contents().as_ptr().cast::<u8>();
        assert_eq!(
            gpu_ptr,
            bytes.as_ptr().cast_mut(),
            "MTLBuffer.contents() must be the exact same address as GpuBytes::as_ptr() \
             — a different address means Metal allocated a second buffer and copied, \
             not registered the existing one"
        );

        // Write through the Metal buffer, read back through `GpuBytes`:
        // proves it is the same memory, not just equal by coincidence.
        unsafe {
            std::ptr::write_bytes(gpu_ptr, 0x55, 130);
        }
        assert_eq!(
            bytes.as_slice(),
            &[0x55u8; 130][..],
            "a write through the Metal buffer must be visible through GpuBytes \
             with no copy in between"
        );

        // Real data must round-trip in the other direction too.
        let real_data: Vec<u8> = (0..130u32).map(|i| (i % 251) as u8).collect();
        unsafe {
            std::ptr::copy_nonoverlapping(real_data.as_ptr(), gpu_ptr, 130);
        }
        let via_metal = unsafe { std::slice::from_raw_parts(gpu_ptr, 130) };
        assert_eq!(via_metal, real_data.as_slice());
        assert_eq!(bytes.as_slice(), real_data.as_slice());
    }

    /// Repeated register/drop cycles must not crash or leak GPU-visible
    /// state across iterations.
    #[test]
    #[ignore = "requires a Metal device"]
    fn register_no_copy_survives_repeated_cycles() {
        let gpu = Gpu::new("");
        for i in 0..200 {
            #[allow(clippy::cast_possible_truncation)]
            let byte = (i % 256) as u8;
            let data = vec![byte; 4096 + i % 1000];
            let bytes = GpuBytes::from_slice(&data);
            // SAFETY: `bytes` outlives `raw_buf` — `raw_buf` is dropped at
            // the end of this loop iteration, before `bytes` is.
            let raw_buf = unsafe { gpu.register_no_copy(&bytes) };
            let via_metal = unsafe {
                std::slice::from_raw_parts(raw_buf.contents().as_ptr().cast::<u8>(), data.len())
            };
            assert_eq!(via_metal, data.as_slice(), "iteration {i}");
        }
    }
}
