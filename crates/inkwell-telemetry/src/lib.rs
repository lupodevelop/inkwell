//! Instrumentation for Inkwell: throughput, per-phase latency, peak RSS.
//!
//! Metrics are registered in `skeg-telemetry`'s dynamic registry, so they
//! appear in [`dump_text`] and its Prometheus export alongside every other
//! user of that registry; this crate provides no exporter of its own.
//!
//! Durations are observed in microseconds, but metric names follow
//! `skeg-telemetry`'s `_duration_seconds` convention because `dump_text`
//! renders histogram sums and bucket bounds in fractional seconds.
//!
//! # Safety
//!
//! [`sample_peak_rss_bytes`] calls `libc::getrusage`. This is the only
//! `unsafe` code in the crate.

#![allow(unsafe_code)]

use std::io;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use skeg_telemetry::MAX_SHARDS;
use skeg_telemetry::dynamic::{self, DynHistogram};

pub mod attrib;

/// Returns `(hits, total)`: how many of `actual`'s entries appear in
/// `predicted`, out of `actual.len()`.
///
/// Recall is measured in this direction, not as overlap, because an oversized
/// `predicted` set would otherwise score trivially well.
#[must_use]
pub fn route_recall_at_k(predicted: &[u32], actual: &[u32]) -> (u64, u64) {
    let hits = actual.iter().filter(|id| predicted.contains(id)).count();
    (
        u64::try_from(hits).unwrap_or(0),
        u64::try_from(actual.len()).unwrap_or(0),
    )
}

fn tokens_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_tokens_total"))
}

fn token_forward_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_token_forward_duration_seconds"))
}

fn layer_forward_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_layer_forward_duration_seconds"))
}

/// The attention half of `layer_forward_histogram`.
fn attn_forward_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_forward_duration_seconds"))
}

fn expert_ffn_forward_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE
        .get_or_init(|| dynamic::register_histogram("inkwell_expert_ffn_forward_duration_seconds"))
}

fn expert_dequant_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_dequant_duration_seconds"))
}

/// The disk-read half of `expert_dequant_histogram`. Backends that upload
/// raw quantized bytes never dequantize, so the combined histogram alone
/// would be misleading for them.
/// The queue-wait component of `expert_read_histogram`: time a demand read
/// spends waiting for a reader worker, before any syscall runs.
fn expert_read_queue_wait_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_read_queue_wait_duration_seconds")
    })
}

/// The syscall component of `expert_read_histogram`: time inside `pread`
/// itself, summed over the workers that served one batch.
fn expert_read_syscall_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE
        .get_or_init(|| dynamic::register_histogram("inkwell_expert_read_syscall_duration_seconds"))
}

/// Byte-cache bookkeeping for one batch: rank updates and eviction, with no
/// disk I/O included.
fn expert_cache_maintenance_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_cache_maintenance_duration_seconds")
    })
}

/// Read jobs handed to reader workers. Divided by tokens, this is the
/// per-token demand-miss rate.
fn expert_reader_jobs_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_expert_reader_jobs_total"))
}

fn expert_read_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_read_duration_seconds"))
}

fn expert_upload_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_upload_duration_seconds"))
}

/// One expert matvec/matmul dispatch's encode + commit + wait time,
/// isolating GPU dispatch and sync cost from the read and upload phases.
fn expert_dispatch_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_dispatch_duration_seconds"))
}

/// The gate+up half of `expert_dispatch_histogram`.
fn expert_dispatch_gate_up_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_dispatch_gate_up_duration_seconds")
    })
}

/// The down half of `expert_dispatch_histogram`.
fn expert_dispatch_down_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_dispatch_down_duration_seconds")
    })
}

/// The fused expert path (`ComputeBackend::moe_experts_fused`: gate, up,
/// `SwiGLU` and down in one command buffer) when taken, as opposed to the
/// separate `gate_up`/`activation`/`down` dispatches above.
fn expert_moe_fused_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_moe_fused_duration_seconds"))
}

/// CPU-side `SwiGLU` activation between the gate+up and down dispatches.
fn expert_activation_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_activation_duration_seconds"))
}

/// Per-position CPU routing cost: router dot products plus the top-k sort.
fn route_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_route_duration_seconds"))
}

/// The GPU-cache key-resolution loop: one key construction and cache lookup
/// per routed expert per projection.
fn expert_resolve_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_resolve_duration_seconds"))
}

/// The weighted-sum accumulation over `hidden_dim` elements per routed
/// expert, after the fused call or the fallback down dispatch.
fn expert_accum_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_expert_accum_duration_seconds"))
}

/// The whole cache-hit dispatch overlapped with the miss group's disk read.
/// Its own inner read time is separately counted by
/// `expert_read_histogram`.
fn expert_hit_overlap_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE
        .get_or_init(|| dynamic::register_histogram("inkwell_expert_hit_overlap_duration_seconds"))
}

/// `attention_forward`'s QKV phase: Q/K/V matmul plus `RoPE`. One of the
/// three phases `attn_forward_histogram` splits into, with
/// `attn_kernel_histogram` and `attn_oproj_histogram`.
fn attn_qkv_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_qkv_duration_seconds"))
}

/// `attention_forward`'s causal-attention kernel: the int8 KV-cache read,
/// scores and weighted sum, separate from QKV and O-projection.
fn attn_kernel_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_kernel_duration_seconds"))
}

/// `attention_forward`'s O-projection phase: the final matmul plus its host
/// readback.
fn attn_oproj_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_oproj_duration_seconds"))
}

/// The CPU-side encode phase of `attn_qkv_histogram`: dispatch encoding up
/// to `endEncoding`, before `commit`.
fn attn_qkv_encode_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_qkv_encode_duration_seconds"))
}

/// The `commit` + `waitUntilCompleted` phase of `attn_qkv_histogram`: GPU
/// execution plus sync stall.
fn attn_qkv_wait_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_qkv_wait_duration_seconds"))
}

/// The encode phase of `attn_oproj_histogram`.
fn attn_oproj_encode_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_oproj_encode_duration_seconds"))
}

/// The `commit` + `waitUntilCompleted` phase of `attn_oproj_histogram`.
fn attn_oproj_wait_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_oproj_wait_duration_seconds"))
}

/// The fully fused decode attention block
/// (`ComputeBackend::attention_block_device_cached`: QKV, `RoPE`, KV append,
/// causal attention and O-projection in one command buffer) when taken,
/// replacing the separate `attn_qkv`/`attn_kernel`/`attn_oproj` commits.
fn attn_fused_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_fused_duration_seconds"))
}

fn moe_fused_encode_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_encode_duration_seconds")
    })
}

fn moe_fused_prep_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_prep_duration_seconds")
    })
}

fn moe_fused_dequant_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_dequant_duration_seconds")
    })
}

fn moe_fused_finish_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_finish_duration_seconds")
    })
}

fn moe_fused_wait_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_wait_duration_seconds")
    })
}

/// GPU-reported execution time of the fused `MoE` command buffer
/// (`GPUEndTime - GPUStartTime`), against which
/// `moe_fused_wait_histogram`'s host-side wait is the sum of execution,
/// scheduling latency, and synchronisation overhead.
fn moe_fused_gpu_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_gpu_duration_seconds")
    })
}

/// Time from `commit` to the GPU actually starting the command buffer
/// (`GPUStartTime - kernelStartTime`): the queue and driver latency a
/// blocking wait pays on top of execution.
fn moe_fused_sched_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_expert_moe_fused_sched_duration_seconds")
    })
}

fn async_gpu_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_async_gpu_duration_seconds"))
}

/// One histogram per fused-attention stage. The names are a fixed set, so
/// an unknown one is dropped rather than registering a new series, the same
/// rule the prefetch predictors follow.
fn attention_stage_histogram(stage: &str) -> Option<&'static DynHistogram> {
    macro_rules! stage_histogram {
        ($($name:literal => $slot:ident),* $(,)?) => {
            match stage {
                $($name => {
                    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
                    Some(*HANDLE.get_or_init(|| {
                        dynamic::register_histogram(concat!(
                            "inkwell_attention_stage_",
                            $name,
                            "_gpu_duration_seconds"
                        ))
                    }))
                })*
                _ => None,
            }
        };
    }
    stage_histogram! {
        "qkv" => qkv,
        "rope" => rope,
        "kv_append" => kv_append,
        "attn_splitk" => attn_splitk,
        "attn_reduce" => attn_reduce,
        "oproj" => oproj,
    }
}

/// The buffer-preparation phase of `attn_fused_histogram`: pooled buffer
/// acquisition for all fused stages, before the command buffer is encoded.
fn attn_fused_prep_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_histogram("inkwell_attn_fused_prep_duration_seconds"))
}

/// The phase of `attn_fused_histogram` after the wait: pooled buffer
/// release plus the fused block's single host readback.
fn attn_fused_readback_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE
        .get_or_init(|| dynamic::register_histogram("inkwell_attn_fused_readback_duration_seconds"))
}

// Route-predictor recall counters. Deliberately a fixed family rather than a
// dynamic label per predictor name: an arbitrary caller-supplied string
// reaching `dynamic::register_counter` could create unbounded metric series.
// Adding a predictor means adding a pair of counters here.
fn prefetch_previous_token_candidates_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_counter("inkwell_prefetch_previous_token_candidates_total")
    })
}

fn prefetch_previous_token_hits_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_prefetch_previous_token_hits_total"))
}

fn prefetch_layer_hotset_candidates_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE
        .get_or_init(|| dynamic::register_counter("inkwell_prefetch_layer_hotset_candidates_total"))
}

fn prefetch_layer_hotset_hits_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_prefetch_layer_hotset_hits_total"))
}

fn prefetch_router_lookahead_candidates_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_counter("inkwell_prefetch_router_lookahead_candidates_total")
    })
}

fn prefetch_router_lookahead_hits_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_prefetch_router_lookahead_hits_total"))
}

fn prefetch_router_lookahead_early_candidates_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_counter("inkwell_prefetch_router_lookahead_early_candidates_total")
    })
}

fn prefetch_router_lookahead_early_hits_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_counter("inkwell_prefetch_router_lookahead_early_hits_total")
    })
}

fn prefetch_demand_wait_histogram() -> &'static DynHistogram {
    static HANDLE: OnceLock<&'static DynHistogram> = OnceLock::new();
    HANDLE.get_or_init(|| {
        dynamic::register_histogram("inkwell_prefetch_demand_wait_duration_seconds")
    })
}

/// Records how many routed-expert slots `predictor` was compared against,
/// the recall denominator. `candidates` counts prediction opportunities
/// checked, not the size of the predicted set.
///
/// Unrecognized predictor names are dropped rather than creating a new
/// metric series.
pub fn record_prefetch_prediction(predictor: &'static str, candidates: u64) {
    let counter = match predictor {
        "previous_token" => prefetch_previous_token_candidates_counter(),
        "layer_hotset" => prefetch_layer_hotset_candidates_counter(),
        "router_lookahead" => prefetch_router_lookahead_candidates_counter(),
        "router_lookahead_early" => prefetch_router_lookahead_early_candidates_counter(),
        _ => return,
    };
    counter[0].fetch_add(candidates, Ordering::Relaxed);
}

/// Records how many of those slots the predictor got right. Summed across
/// calls, `hits / candidates` is the predictor's recall.
pub fn record_prefetch_prediction_hits(predictor: &'static str, hits: u64) {
    let counter = match predictor {
        "previous_token" => prefetch_previous_token_hits_counter(),
        "layer_hotset" => prefetch_layer_hotset_hits_counter(),
        "router_lookahead" => prefetch_router_lookahead_hits_counter(),
        "router_lookahead_early" => prefetch_router_lookahead_early_hits_counter(),
        _ => return,
    };
    counter[0].fetch_add(hits, Ordering::Relaxed);
}

/// Records how long a demand (non-speculative) expert read had to wait.
pub fn record_prefetch_demand_wait(micros: u64) {
    prefetch_demand_wait_histogram().observe(micros);
}

#[must_use]
pub fn prefetch_previous_token_candidates_total() -> u64 {
    dynamic::counter_total(prefetch_previous_token_candidates_counter())
}

#[must_use]
pub fn prefetch_previous_token_hits_total() -> u64 {
    dynamic::counter_total(prefetch_previous_token_hits_counter())
}

#[must_use]
pub fn prefetch_router_lookahead_candidates_total() -> u64 {
    dynamic::counter_total(prefetch_router_lookahead_candidates_counter())
}

#[must_use]
pub fn prefetch_router_lookahead_hits_total() -> u64 {
    dynamic::counter_total(prefetch_router_lookahead_hits_counter())
}

#[must_use]
pub fn prefetch_router_lookahead_early_candidates_total() -> u64 {
    dynamic::counter_total(prefetch_router_lookahead_early_candidates_counter())
}

#[must_use]
pub fn prefetch_router_lookahead_early_hits_total() -> u64 {
    dynamic::counter_total(prefetch_router_lookahead_early_hits_counter())
}

#[must_use]
pub fn prefetch_layer_hotset_candidates_total() -> u64 {
    dynamic::counter_total(prefetch_layer_hotset_candidates_counter())
}

#[must_use]
pub fn prefetch_layer_hotset_hits_total() -> u64 {
    dynamic::counter_total(prefetch_layer_hotset_hits_counter())
}

fn peak_rss_gauge() -> &'static AtomicU64 {
    static HANDLE: OnceLock<&'static AtomicU64> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_gauge("inkwell_peak_rss_bytes"))
}

fn expert_cache_hits_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_expert_cache_hits_total"))
}

fn expert_cache_misses_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_expert_cache_misses_total"))
}

/// GPU `commandBuffer -> commit -> waitUntilCompleted` round trips. One
/// increment per command buffer, whether it dispatches a single operation or
/// a whole batched group, so the count tracks round trips rather than work.
fn gpu_commit_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_gpu_commits_total"))
}

/// Command-buffer failures the backend retried from. Expected to be rare
/// (a transient GPU-recovery event, not a correctness bug); a nonzero rate
/// over a long run is an operational signal.
fn gpu_commit_retry_counter() -> &'static [AtomicU64; MAX_SHARDS] {
    static HANDLE: OnceLock<&'static [AtomicU64; MAX_SHARDS]> = OnceLock::new();
    HANDLE.get_or_init(|| dynamic::register_counter("inkwell_gpu_commit_retries_total"))
}

/// Records one token's full forward pass over all layers, taking `micros`
/// microseconds. Increments the token counter and observes the latency
/// histogram; divide [`tokens_total`] by your own elapsed wall time for
/// tokens per second.
pub fn record_token_forward(micros: u64) {
    tokens_counter()[0].fetch_add(1, Ordering::Relaxed);
    token_forward_histogram().observe(micros);
}

/// Records one layer's forward pass (attention + FFN) completing.
pub fn record_layer_forward(micros: u64) {
    layer_forward_histogram().observe(micros);
}

/// Records the attention-block portion of one layer's forward pass: Q/K/V/O
/// projections, `RoPE` and causal attention.
pub fn record_attn_forward(micros: u64) {
    attn_forward_histogram().observe(micros);
}

/// Records the router and sparse-expert-FFN portion of one layer's forward
/// pass.
pub fn record_expert_ffn_forward(micros: u64) {
    expert_ffn_forward_histogram().observe(micros);
}

/// Records one expert slice's dequantization (I/O + dequant combined).
pub fn record_expert_dequant(micros: u64) {
    expert_dequant_histogram().observe(micros);
}

/// Records the raw-bytes disk read phase of fetching one expert slice,
/// before any dequantization or upload.
pub fn record_expert_read(micros: u64) {
    expert_read_histogram().observe(micros);
}

/// Records how long one batch's demand reads waited for a free reader
/// worker. Separated from [`record_expert_read`] so a scheduling stall is
/// never read as disk latency.
pub fn record_expert_read_queue_wait(micros: u64) {
    expert_read_queue_wait_histogram().observe(micros);
}

/// Records the time one batch spent inside the read syscalls themselves.
pub fn record_expert_read_syscall(micros: u64) {
    expert_read_syscall_histogram().observe(micros);
}

/// Records byte-cache rank updates and eviction for one batch, excluding
/// disk I/O.
pub fn record_expert_cache_maintenance(micros: u64) {
    expert_cache_maintenance_histogram().observe(micros);
}

/// Records `count` read jobs submitted to the reader workers.
pub fn record_expert_reader_jobs(count: u64) {
    expert_reader_jobs_counter()[0].fetch_add(count, Ordering::Relaxed);
}

/// Total read jobs submitted to the reader workers since process start.
#[must_use]
pub fn expert_reader_jobs_total() -> u64 {
    dynamic::counter_total(expert_reader_jobs_counter())
}

/// Records the device-upload phase: CPU dequantization plus upload, or a
/// raw quantized upload, whichever the backend performed.
pub fn record_expert_upload(micros: u64) {
    expert_upload_histogram().observe(micros);
}

/// Records one expert matvec/matmul dispatch's encode, commit and wait time
/// (gate, up, or down projection).
pub fn record_expert_dispatch(micros: u64) {
    expert_dispatch_histogram().observe(micros);
}

/// Records a gate+up dispatch, into both the combined
/// `record_expert_dispatch` histogram and the gate+up one.
pub fn record_expert_dispatch_gate_up(micros: u64) {
    expert_dispatch_histogram().observe(micros);
    expert_dispatch_gate_up_histogram().observe(micros);
}

/// Records a down dispatch, into both the combined
/// `record_expert_dispatch` histogram and the down one.
pub fn record_expert_dispatch_down(micros: u64) {
    expert_dispatch_histogram().observe(micros);
    expert_dispatch_down_histogram().observe(micros);
}

/// Records one fused expert call (gate, up, `SwiGLU` and down in a single
/// command buffer).
pub fn record_expert_moe_fused(micros: u64) {
    expert_moe_fused_histogram().observe(micros);
}

/// Records one CPU-side `SwiGLU` activation pass.
pub fn record_expert_activation(micros: u64) {
    expert_activation_histogram().observe(micros);
}

/// Records one position's CPU routing cost: router dot products plus the
/// top-k sort.
pub fn record_route(micros: u64) {
    route_histogram().observe(micros);
}

/// Records the GPU-cache key-resolution loop for one layer's routed
/// experts.
pub fn record_expert_resolve(micros: u64) {
    expert_resolve_histogram().observe(micros);
}

/// Records the weighted-sum accumulation of the routed experts' outputs.
pub fn record_expert_accum(micros: u64) {
    expert_accum_histogram().observe(micros);
}

/// Records the cache-hit dispatch overlapped with the miss group's read.
pub fn record_expert_hit_overlap(micros: u64) {
    expert_hit_overlap_histogram().observe(micros);
}

/// Records attention's QKV phase: Q/K/V matmul plus `RoPE`.
pub fn record_attn_qkv(micros: u64) {
    attn_qkv_histogram().observe(micros);
}

/// Records attention's causal-attention kernel.
pub fn record_attn_kernel(micros: u64) {
    attn_kernel_histogram().observe(micros);
}

/// Records attention's O-projection phase, including its host readback.
pub fn record_attn_oproj(micros: u64) {
    attn_oproj_histogram().observe(micros);
}

/// Records one fused attention block, replacing the separate QKV, kernel
/// and O-projection commits.
pub fn record_attn_fused(micros: u64) {
    attn_fused_histogram().observe(micros);
}

/// Records the encode phase of the fused `MoE` command buffer, up to
/// `endEncoding`.
pub fn record_moe_fused_encode(micros: u64) {
    moe_fused_encode_histogram().observe(micros);
}

/// Records the work before the fused `MoE` command buffer is encoded:
/// eligibility lookups, pooled buffer acquisition, pipeline queries.
pub fn record_moe_fused_prep(micros: u64) {
    moe_fused_prep_histogram().observe(micros);
}

/// Records the dequantizing fused `MoE` path, taken by layers whose expert
/// format has no fused quantized GPU kernel and so must be dequantized to
/// `f32` on the CPU first.
pub fn record_moe_fused_dequant(micros: u64) {
    moe_fused_dequant_histogram().observe(micros);
}

/// Records the work after the wait: pooled buffer releases and the output
/// readback.
pub fn record_moe_fused_finish(micros: u64) {
    moe_fused_finish_histogram().observe(micros);
}

/// Records the commit and wait phase of the fused `MoE` command buffer.
pub fn record_moe_fused_wait(micros: u64) {
    moe_fused_wait_histogram().observe(micros);
}

/// Records the fused `MoE` command buffer's GPU-reported execution time.
pub fn record_moe_fused_gpu(micros: u64) {
    moe_fused_gpu_histogram().observe(micros);
}

/// Records the fused `MoE` command buffer's commit-to-GPU-start latency.
pub fn record_moe_fused_sched(micros: u64) {
    moe_fused_sched_histogram().observe(micros);
}

/// Records the GPU-reported execution time of an asynchronously submitted
/// command buffer, whose cost is otherwise invisible: the host never blocks
/// on it, but it still occupies the GPU and delays whatever is queued next.
pub fn record_async_gpu(micros: u64) {
    async_gpu_histogram().observe(micros);
}

/// Records one fused-attention stage's GPU-reported execution time. An
/// unrecognised `stage` is dropped.
pub fn record_attention_stage_gpu(stage: &str, micros: u64) {
    if let Some(h) = attention_stage_histogram(stage) {
        h.observe(micros);
    }
}

/// Records the fused attention block's buffer-preparation phase, before
/// encoding.
pub fn record_attn_fused_prep(micros: u64) {
    attn_fused_prep_histogram().observe(micros);
}

/// Records the fused attention block's phase after the wait: buffer
/// release plus the single host readback.
pub fn record_attn_fused_readback(micros: u64) {
    attn_fused_readback_histogram().observe(micros);
}

/// Records the encode phase of the QKV dispatch.
pub fn record_attn_qkv_encode(micros: u64) {
    attn_qkv_encode_histogram().observe(micros);
}

/// Records the commit and wait phase of the QKV dispatch.
pub fn record_attn_qkv_wait(micros: u64) {
    attn_qkv_wait_histogram().observe(micros);
}

/// Records the encode phase of the O-projection dispatch.
pub fn record_attn_oproj_encode(micros: u64) {
    attn_oproj_encode_histogram().observe(micros);
}

/// Records the commit and wait phase of the O-projection dispatch.
pub fn record_attn_oproj_wait(micros: u64) {
    attn_oproj_wait_histogram().observe(micros);
}

/// Total tokens recorded via `record_token_forward` so far, this process.
#[must_use]
pub fn tokens_total() -> u64 {
    dynamic::counter_total(tokens_counter())
}

/// Records one real GPU command-buffer round trip (`commandBuffer -> commit
/// -> waitUntilCompleted`).
pub fn record_gpu_commit() {
    gpu_commit_counter()[0].fetch_add(1, Ordering::Relaxed);
}

/// Total GPU commits recorded via `record_gpu_commit` so far, this process.
#[must_use]
pub fn gpu_commits_total() -> u64 {
    dynamic::counter_total(gpu_commit_counter())
}

/// Records one command-buffer failure that `Gpu::run` retried from.
pub fn record_gpu_commit_retry() {
    gpu_commit_retry_counter()[0].fetch_add(1, Ordering::Relaxed);
}

/// Total retries recorded via `record_gpu_commit_retry` so far, this
/// process.
#[must_use]
pub fn gpu_commit_retries_total() -> u64 {
    dynamic::counter_total(gpu_commit_retry_counter())
}

/// Records a hit against an in-process expert-weight cache: callers
/// increment this whenever they skip a re-upload. Not specific to any model
/// or backend.
pub fn record_expert_cache_hit() {
    expert_cache_hits_counter()[0].fetch_add(1, Ordering::Relaxed);
}

/// Records a miss against the same cache, i.e. a read and upload was
/// needed.
pub fn record_expert_cache_miss() {
    expert_cache_misses_counter()[0].fetch_add(1, Ordering::Relaxed);
}

#[must_use]
pub fn expert_cache_hits_total() -> u64 {
    dynamic::counter_total(expert_cache_hits_counter())
}

#[must_use]
pub fn expert_cache_misses_total() -> u64 {
    dynamic::counter_total(expert_cache_misses_counter())
}

/// Peak resident set size in bytes for this process: a high-water mark, not
/// current RSS. `getrusage` reports `ru_maxrss` in bytes on macOS and KiB on
/// other Unix; both are normalized to bytes here.
///
/// # Errors
///
/// Returns an I/O error if `getrusage` fails.
pub fn sample_peak_rss_bytes() -> io::Result<u64> {
    #[cfg(target_os = "macos")]
    const RSS_UNIT_BYTES: u64 = 1;
    #[cfg(not(target_os = "macos"))]
    const RSS_UNIT_BYTES: u64 = 1024;

    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, zeroed `libc::rusage` the kernel fills in;
    // `getrusage` never retains the pointer past the call.
    let ret = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    if ret != 0 {
        return Err(io::Error::last_os_error());
    }
    let raw = u64::try_from(usage.ru_maxrss).unwrap_or(0);
    Ok(raw * RSS_UNIT_BYTES)
}

/// Samples peak RSS into the `inkwell_peak_rss_bytes` gauge so it appears
/// in [`dump_text`], and returns the sampled value.
///
/// # Errors
///
/// Returns an I/O error if `getrusage` fails.
pub fn record_peak_rss_gauge() -> io::Result<u64> {
    let bytes = sample_peak_rss_bytes()?;
    peak_rss_gauge().store(bytes, Ordering::Relaxed);
    Ok(bytes)
}

/// Text dump of every metric registered in `skeg-telemetry`'s process-wide
/// registry, this crate's and any other user's alike.
#[must_use]
pub fn dump_text() -> String {
    skeg_telemetry::stats::dump_text()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_recall_counts_actual_entries_not_overlap() {
        // Denominator is `actual.len()`, so padding the prediction cannot
        // inflate the score past the two experts really routed.
        assert_eq!(route_recall_at_k(&[1, 2, 3, 4, 5], &[2, 7]), (1, 2));
        assert_eq!(route_recall_at_k(&[9, 8], &[9, 8]), (2, 2));
        assert_eq!(route_recall_at_k(&[], &[3, 4]), (0, 2));
        // A duplicated actual id is two separate opportunities, both hit.
        assert_eq!(route_recall_at_k(&[3], &[3, 3]), (2, 2));
    }

    #[test]
    fn route_recall_counts_duplicate_predictions_only_once_worth_of_credit() {
        // Duplicates in `predicted` must not inflate recall: counting runs
        // over `actual`, so a repeated prediction still scores one hit.
        assert_eq!(route_recall_at_k(&[1, 2, 2], &[2, 3]), (1, 2));
    }

    #[test]
    fn route_recall_with_empty_prediction_is_zero_hits_not_a_panic() {
        assert_eq!(route_recall_at_k(&[], &[2, 3]), (0, 2));
    }

    #[test]
    fn route_recall_top16_prediction_vs_top8_actual() {
        let predicted: Vec<u32> = (0..16).collect();
        let actual: Vec<u32> = (10..18).collect(); // six inside, two outside
        assert_eq!(route_recall_at_k(&predicted, &actual), (6, 8));
    }

    #[test]
    fn route_recall_perfect_prediction_hits_everything() {
        assert_eq!(route_recall_at_k(&[5, 6, 7], &[7, 6, 5]), (3, 3));
    }

    #[test]
    fn records_and_reads_back_token_count() {
        let before = tokens_total();
        record_token_forward(1234);
        // `>=`, not `==`: the counter is process-global and
        // `dump_text_is_nonempty_after_recording` records into it from
        // another test thread. Asserting exclusivity made this test flaky
        // (it fired once under `--workspace`); what it actually means to
        // check is that this call was counted.
        assert!(tokens_total() > before);
    }

    #[test]
    fn records_prefetch_prediction_recall_for_known_predictors_only() {
        let candidates_before = prefetch_previous_token_candidates_total();
        let hits_before = prefetch_previous_token_hits_total();
        record_prefetch_prediction("previous_token", 8);
        record_prefetch_prediction_hits("previous_token", 3);
        assert_eq!(
            prefetch_previous_token_candidates_total(),
            candidates_before + 8
        );
        assert_eq!(prefetch_previous_token_hits_total(), hits_before + 3);

        // An unknown predictor name is dropped, never registered as a new
        // metric series.
        record_prefetch_prediction("made_up_predictor", 100);
        record_prefetch_prediction_hits("made_up_predictor", 100);
        assert_eq!(
            prefetch_previous_token_candidates_total(),
            candidates_before + 8,
            "unknown predictor must not leak into the known counter"
        );
    }

    #[test]
    fn dump_includes_expert_reader_stage_metrics() {
        let jobs_before = expert_reader_jobs_total();
        record_expert_read_queue_wait(17);
        record_expert_read_syscall(31);
        record_expert_cache_maintenance(5);
        record_expert_reader_jobs(3);
        assert_eq!(expert_reader_jobs_total(), jobs_before + 3);
        let dump = dump_text();
        for metric in [
            "inkwell_expert_read_queue_wait_duration_seconds",
            "inkwell_expert_read_syscall_duration_seconds",
            "inkwell_expert_cache_maintenance_duration_seconds",
            "inkwell_expert_reader_jobs_total",
        ] {
            assert!(
                dump.contains(metric),
                "dump should mention {metric}: {dump}"
            );
        }
    }

    #[test]
    fn samples_a_nonzero_rss() {
        let rss = sample_peak_rss_bytes().expect("getrusage should succeed");
        assert!(rss > 0, "peak RSS should be nonzero for a running process");
    }

    #[test]
    fn dump_text_is_nonempty_after_recording() {
        record_token_forward(1);
        record_layer_forward(1);
        record_expert_dequant(1);
        record_peak_rss_gauge().expect("rss sample should succeed");
        let text = dump_text();
        assert!(
            text.contains("inkwell_tokens_total"),
            "dump should mention our counter: {text}"
        );
    }
}
