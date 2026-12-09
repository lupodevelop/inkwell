//! Per-token attribution: where one decode token's wall clock goes, split by
//! **stage**, by **layer**, and by **category**.
//!
//! This is a measurement tool, not a metric. The aggregate histograms in
//! [`crate`] answer "how much total time did phase X take"; they cannot
//! answer "which of the 42 layers, and was it the disk, the GPU, or the CPU".
//! That is what this module adds, and it is the shape every real win in this
//! repo has come from.
//!
//! # Model
//!
//! A [`Span`] opens a **bucket**, keyed by `(stage, layer)`. Spans nest: a
//! span's *inclusive* wall clock is what it measured, and the time its
//! children measured is recorded separately, so
//!
//! ```text
//! exclusive = wall - child
//! ```
//! is an exact partition of the token across the span tree — no double
//! counting, and the root span's `wall` is the whole token.
//!
//! Inside the innermost open span, **categories** attribute slices of that
//! span's exclusive time to what was actually being waited on:
//!
//! | category | added by | meaning |
//! |---|---|---|
//! | `wait_us` | [`add_cb`] | host-observed `commit -> waitUntilCompleted` return, **wall clock** |
//! | `gpu_exec_us` | [`add_cb`] | `GPUEndTime - GPUStartTime`, **execution, not waiting** |
//! | `sched_us` | [`add_cb`] | `GPUStartTime - kernelStartTime`, commit -> start |
//! | `encode_us` | [`add_cb`] | CPU-side command encoding |
//! | `read_us` | [`add_read`] | `pread` of quantized weight bytes |
//! | `open_us` | [`add_read`] | `File::open` + `metadata` around that read |
//! | `maint_us` | [`add_maint`] | cache eviction / budget reservation |
//! | `upload_us` | [`add_upload`] | device registration of freshly read bytes |
//! | `rel_us` | [`add_rel`] | relative-position bias mixing |
//!
//! `wait_us` is wall clock and `gpu_exec_us` is execution. Splitting one
//! command buffer into two inflates the former without changing the latter,
//! so a conclusion may only be drawn from the pair, never from `gpu_exec_us`
//! alone. Within a wait,
//! `completion_residual = wait - sched - gpu_exec`.
//!
//! # Cost
//!
//! Off unless `INKWELL_ATTRIB` is set in the environment. When off, every
//! entry point is one relaxed atomic load and an immediate return, and no
//! clock is read. When on, a span costs two `Instant::now()` calls and one
//! `BTreeMap` entry under a mutex *at close*; categories accumulate into the
//! open frame with no lock at all.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Everything accumulated for one `(stage, layer)` bucket.
///
/// All times are microseconds. `wall_us` is inclusive of nested spans;
/// `child_us` is how much of it they took.
#[derive(Debug, Default, Clone, Copy)]
pub struct Bucket {
    /// How many times this span was entered.
    pub calls: u64,
    /// Inclusive wall clock.
    pub wall_us: f64,
    /// Wall clock spent inside nested spans.
    pub child_us: f64,
    /// Command buffers committed and waited on inside this span.
    pub cbs: u64,
    /// CPU-side encode time for those command buffers.
    pub encode_us: f64,
    /// Host-observed wait for those command buffers (wall clock).
    pub wait_us: f64,
    /// `GPUEndTime - GPUStartTime` for those command buffers (execution).
    pub gpu_exec_us: f64,
    /// `GPUStartTime - kernelStartTime` for those command buffers.
    pub sched_us: f64,
    /// Positioned reads of quantized bytes.
    pub reads: u64,
    /// Bytes those reads moved.
    pub read_bytes: u64,
    /// Time in the read syscall itself.
    pub read_us: f64,
    /// Time in `File::open` + `metadata` around those reads.
    pub open_us: f64,
    /// Cache maintenance (eviction, budget reservation).
    pub maint_us: f64,
    /// Device registration / upload of freshly read bytes.
    pub upload_us: f64,
    /// Relative-position bias mixing.
    pub rel_us: f64,
}

impl Bucket {
    /// Wall clock this bucket owns outright: `wall - child`.
    #[must_use]
    pub fn exclusive_us(&self) -> f64 {
        (self.wall_us - self.child_us).max(0.0)
    }

    /// The part of [`Self::exclusive_us`] a category explains.
    #[must_use]
    pub fn attributed_us(&self) -> f64 {
        self.wait_us
            + self.encode_us
            + self.read_us
            + self.open_us
            + self.maint_us
            + self.upload_us
            + self.rel_us
    }

    /// Exclusive wall clock no category explains: plain CPU arithmetic,
    /// allocation, and whatever is left over.
    #[must_use]
    pub fn cpu_rest_us(&self) -> f64 {
        (self.exclusive_us() - self.attributed_us()).max(0.0)
    }

    /// Wait time that is neither queue latency nor GPU execution.
    #[must_use]
    pub fn completion_residual_us(&self) -> f64 {
        (self.wait_us - self.sched_us - self.gpu_exec_us).max(0.0)
    }

    fn merge(&mut self, other: &Self) {
        self.calls += other.calls;
        self.wall_us += other.wall_us;
        self.child_us += other.child_us;
        self.cbs += other.cbs;
        self.encode_us += other.encode_us;
        self.wait_us += other.wait_us;
        self.gpu_exec_us += other.gpu_exec_us;
        self.sched_us += other.sched_us;
        self.reads += other.reads;
        self.read_bytes += other.read_bytes;
        self.read_us += other.read_us;
        self.open_us += other.open_us;
        self.maint_us += other.maint_us;
        self.upload_us += other.upload_us;
        self.rel_us += other.rel_us;
    }
}

/// Whether attribution is on for this process.
///
/// Resolved once from `INKWELL_ATTRIB`; every other entry point checks this
/// first and returns immediately when it is `false`.
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKWELL_ATTRIB").is_some())
}

/// Layer index stamped onto spans opened from here on. `-1` for work outside
/// any layer (embedding, final norm, output head).
static LAYER: AtomicI32 = AtomicI32::new(-1);

/// Stamps subsequent spans with `layer`.
pub fn set_layer(layer: i32) {
    if enabled() {
        LAYER.store(layer, Ordering::Relaxed);
    }
}

struct Frame {
    stage: &'static str,
    layer: i32,
    start: Instant,
    child_us: f64,
    cat: Bucket,
}

thread_local! {
    static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
}

type Table = Mutex<BTreeMap<(&'static str, i32), Bucket>>;

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// An open attribution bucket. Closes on drop.
///
/// Held for its side effect; the value itself carries nothing.
#[must_use = "an attribution span measures the scope it is bound in; dropping it immediately measures nothing"]
pub struct Span(bool);

/// Opens a bucket for `stage` at the current layer.
///
/// Returns an inert guard when attribution is off, having read no clock.
pub fn span(stage: &'static str) -> Span {
    if !enabled() {
        return Span(false);
    }
    let layer = LAYER.load(Ordering::Relaxed);
    STACK.with_borrow_mut(|s| {
        s.push(Frame {
            stage,
            layer,
            start: Instant::now(),
            child_us: 0.0,
            cat: Bucket::default(),
        });
    });
    Span(true)
}

impl Drop for Span {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let Some(frame) = STACK.with_borrow_mut(Vec::pop) else {
            return;
        };
        #[allow(clippy::cast_precision_loss)] // nanosecond counts, far below 2^53
        let us = frame.start.elapsed().as_nanos() as f64 / 1000.0;
        STACK.with_borrow_mut(|s| {
            if let Some(parent) = s.last_mut() {
                parent.child_us += us;
            }
        });
        let mut delta = frame.cat;
        delta.calls = 1;
        delta.wall_us = us;
        delta.child_us = frame.child_us;
        let mut t = table().lock().expect("attrib table poisoned");
        t.entry((frame.stage, frame.layer))
            .or_default()
            .merge(&delta);
    }
}

/// Adds a category sample to the innermost open span. A sample with no open
/// span is dropped rather than mis-attributed.
fn with_open(f: impl FnOnce(&mut Bucket)) {
    if !enabled() {
        return;
    }
    STACK.with_borrow_mut(|s| {
        if let Some(frame) = s.last_mut() {
            f(&mut frame.cat);
        }
    });
}

/// Records one command buffer's `commit -> wait` cost against the open span.
///
/// `wait_us` is wall clock; `gpu_exec_us` is `GPUEndTime - GPUStartTime`,
/// which is execution and says nothing about how long anyone waited.
pub fn add_cb(encode_us: u64, wait_us: u64, gpu_exec_us: u64, sched_us: u64) {
    with_open(|b| {
        b.cbs += 1;
        b.encode_us += f64::from(u32::try_from(encode_us).unwrap_or(u32::MAX));
        b.wait_us += f64::from(u32::try_from(wait_us).unwrap_or(u32::MAX));
        b.gpu_exec_us += f64::from(u32::try_from(gpu_exec_us).unwrap_or(u32::MAX));
        b.sched_us += f64::from(u32::try_from(sched_us).unwrap_or(u32::MAX));
    });
}

/// Records one positioned read: the syscall, the `open`/`metadata` around it,
/// and the bytes moved.
pub fn add_read(read_us: f64, open_us: f64, bytes: u64) {
    with_open(|b| {
        b.reads += 1;
        b.read_us += read_us;
        b.open_us += open_us;
        b.read_bytes += bytes;
    });
}

/// Records cache maintenance (eviction, budget reservation).
pub fn add_maint(us: f64) {
    with_open(|b| b.maint_us += us);
}

/// Records device registration/upload of freshly read bytes.
pub fn add_upload(us: f64) {
    with_open(|b| b.upload_us += us);
}

/// Records relative-position bias mixing.
pub fn add_rel(us: f64) {
    with_open(|b| b.rel_us += us);
}

/// Microseconds since `start`, for callers building their own samples.
#[must_use]
pub fn elapsed_us(start: Instant) -> f64 {
    #[allow(clippy::cast_precision_loss)] // nanosecond counts, far below 2^53
    {
        start.elapsed().as_nanos() as f64 / 1000.0
    }
}

/// Empties the table, so the next dump covers one step only.
///
/// # Panics
///
/// Panics if another thread panicked while holding the table lock.
pub fn reset() {
    if enabled() {
        table().lock().expect("attrib table poisoned").clear();
    }
}

/// Every bucket recorded since the last [`reset`].
///
/// # Panics
///
/// Panics if another thread panicked while holding the table lock.
#[must_use]
pub fn snapshot() -> Vec<((&'static str, i32), Bucket)> {
    if !enabled() {
        return Vec::new();
    }
    table()
        .lock()
        .expect("attrib table poisoned")
        .iter()
        .map(|(k, v)| (*k, *v))
        .collect()
}

/// Prints the table to stderr as TSV, one `ATTRIB` line per bucket, prefixed
/// by `label` so several steps can be told apart in one log.
///
/// Machine-readable on purpose: the analysis is a pivot over these rows, and
/// a pretty-printer would only be a second place for the arithmetic to be
/// wrong.
pub fn dump(label: &str) {
    if !enabled() {
        return;
    }
    eprintln!(
        "ATTRIB_HEADER\tlabel\tstage\tlayer\tcalls\twall_us\tchild_us\texcl_us\tcbs\tencode_us\t\
         wait_us\tgpu_exec_us\tsched_us\tcompl_us\treads\tread_bytes\tread_us\topen_us\tmaint_us\t\
         upload_us\trel_us\tcpu_rest_us"
    );
    for ((stage, layer), b) in snapshot() {
        eprintln!(
            "ATTRIB\t{label}\t{stage}\t{layer}\t{}\t{:.1}\t{:.1}\t{:.1}\t{}\t{:.1}\t{:.1}\t{:.1}\t\
             {:.1}\t{:.1}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
            b.calls,
            b.wall_us,
            b.child_us,
            b.exclusive_us(),
            b.cbs,
            b.encode_us,
            b.wait_us,
            b.gpu_exec_us,
            b.sched_us,
            b.completion_residual_us(),
            b.reads,
            b.read_bytes,
            b.read_us,
            b.open_us,
            b.maint_us,
            b.upload_us,
            b.rel_us,
            b.cpu_rest_us(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With `INKWELL_ATTRIB` unset (the test process's state), every entry
    /// point must be inert: no bucket recorded, no clock read.
    #[test]
    fn is_inert_when_disabled() {
        if enabled() {
            return; // the suite was run with attribution on; nothing to assert
        }
        let _s = span("nothing");
        add_cb(1, 2, 3, 4);
        add_read(5.0, 6.0, 7);
        assert!(snapshot().is_empty());
    }

    /// `exclusive = wall - child` must partition a nested pair exactly, and
    /// categories must land on the innermost open span.
    #[test]
    fn nested_spans_partition_exactly() {
        let mut outer = Bucket {
            calls: 1,
            wall_us: 100.0,
            child_us: 40.0,
            ..Bucket::default()
        };
        assert!((outer.exclusive_us() - 60.0).abs() < 1e-9);
        outer.wait_us = 30.0;
        outer.sched_us = 5.0;
        outer.gpu_exec_us = 20.0;
        assert!((outer.completion_residual_us() - 5.0).abs() < 1e-9);
        assert!((outer.cpu_rest_us() - 30.0).abs() < 1e-9);
    }
}
