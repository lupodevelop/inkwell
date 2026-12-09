//! Metal implementation of `ComputeBackend`.
//!
//! `matmul` tries a tiled `simdgroup_matrix` kernel first
//! (`gemm_tiled.metal`, `half` inputs), falling back to the naive
//! one-thread-per-output kernels in `gemv.metal` for shapes the tile
//! kernel doesn't fit (`k_dim % 8 != 0` or `n % 32 != 0`) and for
//! `matvec`, which has no tiled equivalent. Quantized weights are
//! dequantized inside the fused kernels rather than on the CPU.
//!
//! # Safety
//!
//! Metal FFI via `objc2` is inherently unsafe (raw buffer pointers,
//! `ObjC` message sends), so this crate opts out of the workspace's
//! `unsafe_code = "deny"` lint. Every other crate stays unsafe-free.

#![cfg(target_os = "macos")]
#![allow(unsafe_code)]

mod attention;
mod backend;
pub mod device_info;
mod gpu;
mod matmul;
mod moe;
mod moe_graph;

use std::cell::RefCell;
use std::collections::HashMap;

use inkwell_core::{AlignSpec, BackendError, ComputeBackend, DeviceHandle, RopeStyle};
use objc2_metal::MTLComputePipelineState;

const KERNEL_SOURCE: &str = concat!(
    include_str!("gemv.metal"),
    include_str!("gemm_tiled.metal"),
    include_str!("gemv_q2k.metal"),
    include_str!("gemv_q3k.metal"),
    include_str!("gemv_q4k.metal"),
    include_str!("gemv_q5k.metal"),
    include_str!("gemv_q6k.metal"),
    include_str!("gemv_iq2xxs.metal"),
    include_str!("gemv_iq3xxs.metal"),
    include_str!("gemv_iq4xs.metal"),
    include_str!("gemv_iq2s.metal"),
    include_str!("gemv_iq1s.metal"),
    include_str!("gemv_q8_0.metal"),
    include_str!("attention.metal"),
    include_str!("rope.metal"),
    include_str!("kv_quantize.metal"),
    include_str!("device_ops.metal"),
    include_str!("swiglu.metal"),
    include_str!("moe_graph.metal")
);

/// One simdgroup-matrix tile's edge length. `gemm_tiled_f16` requires `N`
/// to be a multiple of this and pads `M` up to one.
const TILE: usize = 32;

/// `Q2_K` super-block size (elements) and on-disk byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_Q2_K_SIZE` and `gemv_q2k.metal`.
const Q2K_QK: usize = 256;
const Q2K_BLOCK_SIZE: usize = 84;

/// `Q3_K` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_Q3_K_SIZE`.
const Q3K_QK: usize = 256;
const Q3K_BLOCK_SIZE: usize = 110;

/// `Q4_K` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_Q4_K_SIZE`.
const Q4K_QK: usize = 256;
const Q4K_BLOCK_SIZE: usize = 144;

/// `Q5_K` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_Q5_K_SIZE`.
const Q5K_QK: usize = 256;
const Q5K_BLOCK_SIZE: usize = 176;

/// `Q6_K` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_Q6_K_SIZE`.
const Q6K_QK: usize = 256;
const Q6K_BLOCK_SIZE: usize = 210;

/// `IQ2_XXS` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_IQ2_XXS_SIZE`.
const IQ2XXS_QK: usize = 256;
const IQ2XXS_BLOCK_SIZE: usize = 66;

/// `IQ3_XXS` super-block size and byte size. Must match
/// `inkwell_gguf::dequant`'s `QK_K`/`BLOCK_IQ3_XXS_SIZE`.
const IQ3XXS_QK: usize = 256;
const IQ3XXS_BLOCK_SIZE: usize = 98;
/// `IQ4_XS` super-block size and byte size, matching `inkwell_gguf::dequant`.
const IQ4XS_QK: usize = 256;
const IQ4XS_BLOCK_SIZE: usize = 136;
/// Preferred simdgroups per threadgroup in the SIMD-cooperative GEMV
/// kernels.
///
/// Must be clamped per pipeline against
/// `maxTotalThreadsPerThreadgroup() / 32` — that limit depends on the
/// kernel's register pressure, and dispatching past it does NOT error, it
/// silently produces wrong results. Use [`simdgroups_for`].
const GATE_SIMDGROUPS: usize = 8;

/// Simdgroups that `pipeline` can actually take, capped at
/// [`GATE_SIMDGROUPS`].
fn simdgroups_for(pipeline: &gpu::Pipeline) -> usize {
    (pipeline.maxTotalThreadsPerThreadgroup().max(32) / 32).clamp(1, GATE_SIMDGROUPS)
}

/// Output rows each simdgroup handles. Must match `ROWS_PER_SIMDGROUP` in
/// `gemv_iq2xxs.metal`.
const ROWS_PER_SIMDGROUP: usize = 4;

/// Output rows per simdgroup in the llama.cpp-derived GEMVs that use the
/// `_r4` entry point (`Q5_K` plain and merged, `IQ1_S`). Must match the
/// entry points those `.metal` files instantiate.
///
/// `Q6_K` and `Q8_0` deliberately use `_r2` instead — see
/// [`MetalBackend::lcpp_gemv_for`] and [`LCPP_Q6K_ROWS_PER_SIMDGROUP`].
const LCPP_ROWS_PER_SIMDGROUP: usize = 4;

/// Output rows per simdgroup for the `Q6_K` ports, plain and grouped. Two,
/// not four, and measured: 188.0 vs 187.4 GB/s at 4096 rows and 172.4 vs
/// 169.8 at 32768 — the same ordering llama.cpp's own `N_R0_Q6_K = 2`
/// encodes, and the opposite of `Q5_K`'s.
const LCPP_Q6K_ROWS_PER_SIMDGROUP: usize = 2;

/// Output rows per simdgroup for the `Q8_0` ports, matching llama.cpp's
/// `N_R0_Q8_0 = 2`.
const LCPP_Q8_0_ROWS_PER_SIMDGROUP: usize = 2;

/// One of the llama.cpp-derived GEMVs, with the rows-per-simdgroup its entry
/// point was instantiated at. The two travel together because the dispatch
/// grid depends on both and the right value differs per format.
#[derive(Clone, Copy)]
struct LcppGemv<'a> {
    pipeline: &'a gpu::Pipeline,
    rows_per_simdgroup: usize,
}

impl LcppGemv<'_> {
    /// `(threads_per_threadgroup, threadgroups)` for `n` output rows.
    ///
    /// `n` need not be a multiple of `simdgroups * nr0` — every ported kernel
    /// carries its own tail guard, added on top of llama.cpp's, which relies
    /// on its callers' row counts dividing evenly. Production shapes (4096,
    /// 6144) divide anyway.
    fn grid(self, n: usize) -> (usize, usize) {
        let sg = simdgroups_for(self.pipeline);
        (sg * 32, n.div_ceil(sg * self.rows_per_simdgroup))
    }
}

/// One llama.cpp-derived kernel plus the whole dispatch shape it wants, so a
/// call site can take the `rows == 1` port and its `2 <= rows <= 8` sibling
/// through one branch. See [`MetalBackend::lcpp_plan`].
#[derive(Clone, Copy)]
struct QuantGemmPlan<'a> {
    pipeline: &'a gpu::Pipeline,
    /// Output rows per simdgroup the entry point was instantiated at.
    rows_per_simdgroup: usize,
    /// Grid extent along the input-row axis: `rows` for the single-row port
    /// (whose grid `y` extent *is* the batch), `ceil(rows / mr)` for the
    /// small-batch ports (whose `y` extent is the tile count).
    grid_rows: usize,
    /// Whether the kernel takes `rows` as a sixth binding at buffer(5).
    binds_rows: bool,
}

impl QuantGemmPlan<'_> {
    /// `(threads_per_threadgroup, threadgroups along the output-row axis)`
    /// for `n` output rows. Only the second depends on `n`, which is why a
    /// call site with several weights of one format resolves the plan once
    /// and calls this per weight.
    fn grid(self, n: usize) -> (usize, usize) {
        let sg = simdgroups_for(self.pipeline);
        (sg * 32, n.div_ceil(sg * self.rows_per_simdgroup))
    }
}

/// Widest input-row count the small-batch ports take. Past it llama.cpp
/// switches to its tiled matrix-matrix kernel and we keep `gemm_batch_*`;
/// see [`MetalBackend::lcpp_multirow_tile`].
const LCPP_MULTIROW_MAX_ROWS: usize = 8;

/// One of the llama.cpp-derived small-batch GEMVs
/// (`gemv_*_llamacpp_mr{1,2,3,4,5}`), with the two tiling factors its entry
/// point was instantiated at.
///
/// Unlike [`LcppGemv`] these take a **sixth** binding, `rows`, at buffer(5):
/// the single-row ABI never needed one because the dispatch grid's `y` extent
/// *was* the input row count. Here that extent is the number of `mr`-row
/// tiles, so the tail has to be passed explicitly. `x` (`[rows, k_dim]`) and
/// `y` (`[rows, n]`) keep exactly the `gemm_batch_*` layout, so a call site
/// swaps one for the other by changing the pipeline, the grid, and appending
/// that one buffer.
#[derive(Clone, Copy)]
struct LcppGemvMultirow<'a> {
    pipeline: &'a gpu::Pipeline,
    /// Output rows per simdgroup (`nr0`).
    rows_per_simdgroup: usize,
    /// Input rows per threadgroup (llama.cpp's `r1ptg`).
    rows_per_threadgroup: usize,
}

// Deliberately no `grid` of its own: the dispatch shape comes from
// [`QuantGemmPlan`], which both ported families share, so there is one place
// that turns a kernel choice into a grid.

/// `IQ2_S` super-block size and byte size, matching `inkwell_gguf::dequant`.
const IQ2S_QK: usize = 256;
const IQ2S_BLOCK_SIZE: usize = 82;
/// `IQ1_S` super-block size and byte size, matching `inkwell_gguf::dequant`.
const IQ1S_QK: usize = 256;
const IQ1S_BLOCK_SIZE: usize = 50;
/// `Q8_0` block size (elements) and byte size, matching
/// `inkwell_gguf::dequant`'s `QK8_0`/`BLOCK_Q8_0_SIZE` and `gemv_q8_0.metal`.
/// Note the block is 32 elements here, not the K-quants' 256.
const Q80_QK: usize = 32;
const Q80_BLOCK_SIZE: usize = 34;
/// `F32` "block": one element, four bytes. Not a quantization at all, but
/// carrying it through the same `(qk, block_size)` arithmetic lets an `F32`
/// weight be registered no-copy and multiplied in place like any other.
const F32_QK: usize = 1;
const F32_BLOCK_SIZE: usize = 4;

/// Must match `attention.metal`'s `constant uint DECODE_SPLIT_K`.
const DECODE_SPLIT_K: usize = 8;

/// One simdgroup's lane count and the threadgroup size for
/// `causal_self_attention_int8kv_decode_splitk`. Must match
/// `attention.metal`'s `constant uint SIMD_WIDTH`.
const DECODE_SPLIT_K_SIMD_WIDTH: usize = 32;

/// Lanes per head in the split-K reduce kernel: one simdgroup, splitting
/// `head_dim` between them. Must match `attention.metal`'s `REDUCE_LANES`,
/// whose per-lane register array bounds `head_dim` at 8 times this.
const DECODE_REDUCE_LANES: usize = 32;

/// A [`MetalBackend::matvec_grouped8_iq2xxs_submit`] dispatch, submitted
/// but not yet waited on.
struct PendingGroupedIq2xxs {
    pending: gpu::PendingCommandBuffer,
    y_buf: gpu::Buffer<f32>,
    count: usize,
    n: usize,
}

impl PendingGroupedIq2xxs {
    /// Blocks until the dispatch finishes, then splits the flat output
    /// buffer into one `Vec<f32>` per grouped weight — the same shape
    /// [`MetalBackend::matvec_grouped8_iq2xxs`] returns synchronously.
    fn wait(self) -> Vec<Vec<f32>> {
        self.pending.wait();
        let flat = self.y_buf.as_slice();
        (0..self.count)
            .map(|e| flat[e * self.n..(e + 1) * self.n].to_vec())
            .collect()
    }
}

/// One weight's prepared (allocated, grid-shaped) dispatch inputs for
/// [`MetalBackend::matmul_batch_same_format_quantized`], split out so that
/// every fallible or allocating step happens before the shared encoder
/// opens.
/// One projection resolved against the device: its format, its quantized
/// buffer, the batched kernel for that format, and how many output rows it
/// produces. See `MetalBackend::resolve_projection_group`.
type ResolvedProjection<'a> = (
    inkwell_gguf::GgmlType,
    &'a gpu::Buffer<u8>,
    &'a gpu::Pipeline,
    usize,
);

struct PreparedQkMatmul<'a> {
    qw: &'a gpu::Buffer<u8>,
    y_buf: gpu::Buffer<f32>,
    n_buf: gpu::Buffer<u32>,
    num_groups_n: usize,
    threads_per_group_n: usize,
    /// Grid extent along the input-row axis; see [`QuantGemmPlan::grid_rows`].
    /// `rows` for everything but the small-batch ports.
    grid_rows: usize,
    /// Whether this weight's kernel takes `rows` at buffer(5); see
    /// [`QuantGemmPlan::binds_rows`].
    binds_rows: bool,
}

/// A persistent, GPU-resident int8 KV cache; see
/// [`ComputeBackend::alloc_kv_cache_device`].
///
/// Pre-allocated to `capacity` positions: a Metal buffer cannot grow in
/// place, so appends beyond `capacity` are an error rather than a
/// reallocation.
struct GpuKvCache {
    k: gpu::Buffer<i8>,
    k_scales: gpu::Buffer<f32>,
    v: gpu::Buffer<i8>,
    v_scales: gpu::Buffer<f32>,
    len: usize,
    capacity: usize,
    dim: usize,
    head_dim: usize,
}

pub struct MetalBackend {
    gpu: gpu::Gpu,
    gemv_pipeline: gpu::Pipeline,
    gemm_batch_pipeline: gpu::Pipeline,
    gemm_tiled_pipeline: gpu::Pipeline,
    gemv_q2k_pipeline: gpu::Pipeline,
    gemm_batch_q2k_pipeline: gpu::Pipeline,
    gemv_q3k_pipeline: gpu::Pipeline,
    gemm_batch_q3k_pipeline: gpu::Pipeline,
    /// `Q4_K`/`Q5_K`, with no ICB counterparts: multi-weight batching for
    /// new formats uses direct group-bind dispatch instead.
    gemv_q4k_pipeline: gpu::Pipeline,
    gemm_batch_q4k_pipeline: gpu::Pipeline,
    gemv_q5k_pipeline: gpu::Pipeline,
    gemm_batch_q5k_pipeline: gpu::Pipeline,
    /// See `gemv_q8_0.metal`. `Q8_0` had no fused kernel until K1, so
    /// `upload_quantized` dequantized it to `f32` on the CPU.
    gemv_q8zero_pipeline: gpu::Pipeline,
    gemm_batch_q8zero_pipeline: gpu::Pipeline,
    gemv_q6k_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `Q6_K` GEMV, 2 output rows per simdgroup (`_r2`).
    /// Same `(x, w, y, k_dim, n_total)` ABI as `gemm_batch_q6k_fused` but
    /// **`rows == 1` only**, like the rest of this family. Replaces a
    /// one-thread-per-output-row kernel that had no SIMD-cooperative variant,
    /// which is why its margin is the widest measured: 6.7-16.9 -> 170-188
    /// GB/s. See [`MetalBackend::set_llamacpp_kernels`].
    gemv_q6k_llamacpp_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `Q6_K` shared-expert grouped GEMV; grouped-4 ABI.
    gemv_q6k_llamacpp_grouped4_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `Q8_0` shared-expert grouped GEMV; grouped-4 ABI.
    gemv_q8zero_llamacpp_grouped4_pipeline: gpu::Pipeline,
    /// llama.cpp-derived single-matrix `Q8_0` GEMV, 2 output rows per
    /// simdgroup (`_r2`). Same `(x, w, y, k_dim, n_total)` ABI as
    /// `gemm_batch_q8_0_fused`, **`rows == 1` only**. Inkling's `attn_r`
    /// (`[4096, 512]`) is the shape that needed it: 512 output rows meant
    /// `gemm_batch_q8_0_fused` ran as a *single* 512-thread threadgroup —
    /// one GPU core, 7.2 GB/s. See [`MetalBackend::set_llamacpp_kernels`].
    gemv_q8zero_llamacpp_pipeline: gpu::Pipeline,
    gemm_batch_q6k_pipeline: gpu::Pipeline,
    /// The three halves of Inkling's shared-expert triple (`Q5_K` gate,
    /// `Q6_K` up, `Q8_0` down), each binding both shared experts of a layer
    /// on one dispatch; see `moe_experts_fused_grouped_q5q6q8_device`.
    gemv_q5k_grouped4_simd_pipeline: gpu::Pipeline,
    gemv_q6k_grouped4_simd_pipeline: gpu::Pipeline,
    gemv_q8zero_grouped4_simd_pipeline: gpu::Pipeline,
    gemv_iq2xxs_pipeline: gpu::Pipeline,
    gemm_batch_iq2xxs_pipeline: gpu::Pipeline,
    /// Single-matrix `IQ3_XXS` GEMV. There is no batched `matmul`
    /// counterpart: no caller ever runs `matmul` against a down-projection
    /// handle.
    gemv_iq3xxs_pipeline: gpu::Pipeline,
    /// `N` different inputs against `N` different weights in one dispatch;
    /// see `gemv_iq3xxs_grouped8_multix` in `gemv_iq3xxs.metal`.
    gemv_iq3xxs_grouped8_multix_pipeline: gpu::Pipeline,
    /// See `gemv_iq4xs_grouped8_multix` in `gemv_iq4xs.metal`.
    gemv_iq4xs_grouped8_multix_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `IQ4_XS` routed down projection, `multix` ABI, 4
    /// rows per simdgroup. Replaces the only routed-path kernel that had no
    /// SIMD-cooperative form at all: 22.1 -> 132.1 GB/s.
    gemv_iq4xs_llamacpp_multix_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `IQ3_XXS` routed down projection, `multix` ABI, 4
    /// rows per simdgroup (the kernel it replaces has one): 48.9 -> 74.8
    /// GB/s. Codebook-gather bound like the other IQ formats, hence the
    /// narrower margin.
    gemv_iq3xxs_llamacpp_multix_pipeline: gpu::Pipeline,
    /// Single-matrix `IQ4_XS` GEMV for the `matvec`/`matmul` paths.
    gemv_iq4xs_pipeline: gpu::Pipeline,
    /// Single-matrix `IQ1_S` GEMV for the `matvec` path; see
    /// `gemv_iq1s_fused` in `gemv_iq1s.metal`.
    gemv_iq1s_pipeline: gpu::Pipeline,
    /// `N` different `IQ1_S` expert weight matrices bound directly in one
    /// dispatch against a shared input row; see `gemv_iq1s_grouped8_simd` in
    /// `gemv_iq1s.metal`. Same SIMD-cooperative geometry as
    /// `gemv_iq2xxs_grouped8_simd_pipeline`, used by
    /// `moe_experts_fused_grouped_iq2_iq3_device` for the (`IQ1_S`,
    /// `IQ1_S`, `IQ3_XXS`) expert triple.
    gemv_iq1s_grouped8_simd_pipeline: gpu::Pipeline,
    gemv_iq1s_grouped8_multix_simd_pipeline: gpu::Pipeline,
    gemv_iq1s_llamacpp_multix_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `IQ1_S` routed gate/up GEMV, staged-codebook
    /// variant. Identical grouped-8 ABI and identical grid geometry to
    /// `gemv_iq1s_grouped8_simd_pipeline`
    /// ([`LCPP_ROWS_PER_SIMDGROUP`] equals [`ROWS_PER_SIMDGROUP`]), so this
    /// is a pipeline swap and nothing else.
    ///
    /// `_r4_staged`, not `_r4`: copying the whole 16KB `iq1s_grid` into
    /// threadgroup memory measured 42.1 GB/s against 21.1 for the
    /// `constant`-space twin at the real routed shape (6 experts, 2048 rows,
    /// k 4096) — the largest single-kernel win in this arc. The pre-port
    /// comment in `gemv_iq1s.metal` had rejected staging on occupancy
    /// grounds; that verdict was reached against a loop shape that hit the
    /// table four times as often per activation load, and did not survive
    /// re-measurement. Not a threadgroup-size effect: `_r4` sits at 21.1 at
    /// 2, 8 and 16 simdgroups, while staging rises 24.1 -> 39.6 -> 42.1 as
    /// the fixed 16KB copy is amortized over more simdgroups, flat by 8
    /// (42.3-42.4 at 16). [`simdgroups_for`] returns 8 here, so the dispatch site
    /// needs no special case. Unlike the `Q5_K` GEMVs it has no
    /// `rows == 1` restriction to state, because the grouped kernels never
    /// had a batch dimension in the first place: the grid's `y` axis is the
    /// expert slot. See [`MetalBackend::set_llamacpp_kernels`].
    gemv_iq1s_llamacpp_pipeline: gpu::Pipeline,
    /// See `gemv_iq2s_grouped8`.
    gemv_iq2s_grouped8_pipeline: gpu::Pipeline,
    /// SIMD-cooperative `IQ2_XXS` gate/up; see `gemv_iq2xxs_grouped8_simd`.
    gemv_iq2xxs_grouped8_simd_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `IQ2_XXS` routed gate/up GEMV. Identical grouped-8
    /// ABI and identical grid geometry to
    /// `gemv_iq2xxs_grouped8_simd_pipeline`, so this is a pipeline swap.
    /// The threadgroup-staged codebook variant, which measured 55.6 GB/s
    /// against 51.2 for the `constant`-space one — llama.cpp's own choice,
    /// re-confirmed against the new loop shape. See [`MetalBackend::set_llamacpp_kernels`].
    gemv_iq2xxs_llamacpp_grouped8_pipeline: gpu::Pipeline,
    /// SIMD-cooperative `IQ3_XXS` down; see
    /// `gemv_iq3xxs_grouped8_multix_simd`.
    gemv_iq3xxs_grouped8_multix_simd_pipeline: gpu::Pipeline,
    /// Q/K/V in one dispatch; see `gemm_qkv_q5k_fused_simd`.
    gemm_qkv_q5k_simd_pipeline: gpu::Pipeline,
    /// llama.cpp-derived merged Q/K/V `Q5_K` GEMV, 4 output rows per
    /// simdgroup. Same ABI and same `rows == 1` requirement as
    /// `gemm_qkv_q5k_simd_pipeline`; see [`MetalBackend::set_llamacpp_kernels`].
    gemv_qkv_q5k_llamacpp_pipeline: gpu::Pipeline,
    /// Measurement-only `MoE` bandwidth floor; see `bandwidth_floor_iq2xxs`.
    /// Arithmetic-free kernels that touch the same memory in the same
    /// dispatch shape as the real ones, so a measured floor for the access
    /// pattern exists to compare against. Only the diagnostics use them.
    #[cfg_attr(not(test), allow(dead_code))]
    bandwidth_floor_iq2xxs_pipeline: gpu::Pipeline,
    /// Measurement-only bandwidth floor; see `bandwidth_floor_q5k`.
    #[cfg_attr(not(test), allow(dead_code))]
    bandwidth_floor_q5k_pipeline: gpu::Pipeline,
    /// SIMD-cooperative `Q5_K` batch GEMM, used for attention QKV and
    /// O-projection. Kept as the `rows > 1` path and as the
    /// `INKWELL_LCPP_KERNELS=0` fallback for `rows == 1`.
    gemm_batch_q5k_simd_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `Q5_K` GEMV, 4 output rows per simdgroup. Same
    /// `(x, w, y, k_dim, n_total)` ABI as `gemm_batch_q5k_fused_simd` but
    /// **`rows == 1` only**: it spends the grid's row axis on the output row
    /// range, so it has no batch dimension to spend. See
    /// [`MetalBackend::set_llamacpp_kernels`].
    gemv_q5k_llamacpp_pipeline: gpu::Pipeline,
    /// llama.cpp-derived `Q5_K` shared-expert grouped GEMV. Our grouped-4 ABI
    /// (4 weight slots, `count`, `x_stride`); see
    /// `gemv_q5k_llamacpp_grouped4`.
    gemv_q5k_llamacpp_grouped4_pipeline: gpu::Pipeline,
    /// llama.cpp-derived small-batch GEMVs, `gemv_*_llamacpp_mr{1,2,3,4,5}`
    /// indexed by `mr - 1`. The `2 <= rows <= 8` counterpart of
    /// `gemv_*_llamacpp_*` above, replacing `gemm_batch_*` there; see
    /// [`LcppGemvMultirow`] and [`MetalBackend::lcpp_gemv_multirow_for`].
    gemv_q5k_llamacpp_mr_pipelines: [gpu::Pipeline; 5],
    /// `Q6_K` small-batch ports; see `gemv_q5k_llamacpp_mr_pipelines`.
    gemv_q6k_llamacpp_mr_pipelines: [gpu::Pipeline; 5],
    /// `Q8_0` small-batch ports; see `gemv_q5k_llamacpp_mr_pipelines`.
    gemv_q8zero_llamacpp_mr_pipelines: [gpu::Pipeline; 5],
    /// Fused causal self-attention against an int8 KV cache: one thread per
    /// (query row, head), online softmax. Used for prefill (`q_len > 1`),
    /// where `q_len * num_heads` threads give adequate occupancy.
    causal_self_attention_int8kv_pipeline: gpu::Pipeline,
    /// Split-K decode path (`q_len == 1`), where the single-pass kernel
    /// above would only produce `num_heads` threads. See
    /// `causal_self_attention_int8kv_decode_splitk` in `attention.metal`.
    causal_self_attention_int8kv_decode_splitk_pipeline: gpu::Pipeline,
    causal_self_attention_int8kv_decode_reduce_pipeline: gpu::Pipeline,
    /// GPU `RoPE` (`rope_at` in `rope.metal`), also dispatched inside
    /// `qkv_with_rope_fused`'s shared encoder.
    rope_at_pipeline: gpu::Pipeline,
    /// GPU KV-cache int8 quantize-and-append (`kv_quantize_append` in
    /// `kv_quantize.metal`): appends device-resident K/V activations to a
    /// persistent cache buffer with no host round trip.
    kv_quantize_append_pipeline: gpu::Pipeline,
    swiglu_pipeline: gpu::Pipeline,
    rms_norm_pipeline: gpu::Pipeline,
    add_pipeline: gpu::Pipeline,
    weighted_sum_experts_pipeline: gpu::Pipeline,
    /// Group-bind dispatch (`gemv_iq2xxs_grouped8` in `gemv_iq2xxs.metal`):
    /// up to 8 expert weight buffers bound directly on one
    /// `MTLComputeCommandEncoder`, one dispatch instead of up to 8 separate
    /// `matvec` calls. Built with `pipeline()`, not `pipeline_icb()` — this
    /// kernel never runs inside an indirect command.
    gemv_iq2xxs_grouped8_pipeline: gpu::Pipeline,
    /// As `gemv_iq2xxs_grouped8_pipeline`, but for
    /// `gemv_iq2xxs_grouped8_multix`: `N` different inputs against `N`
    /// different weight buffers in one dispatch, the shape the
    /// down-projection needs.
    gemv_iq2xxs_grouped8_multix_pipeline: gpu::Pipeline,
    /// ICB-capable copies of the `gemv_q{2,3,6}k_fused` pipelines. Binding
    /// inside an indirect compute command requires a pipeline built via
    /// `gpu::Gpu::pipeline_icb`; a plain `pipeline()` one cannot be bound
    /// there. Used by `matvec_multi`'s ICB path, separate from
    /// `gemv_q{2,3,6}k_pipeline` even though both wrap the same kernel
    /// function.
    ///
    /// There is deliberately no `Iq2Xxs` entry: `icb_pipeline_for` returns
    /// `None` for that format, so `matvec_multi` uses its per-call `matvec`
    /// fallback instead.
    gemv_q2k_icb_pipeline: gpu::Pipeline,
    gemv_q3k_icb_pipeline: gpu::Pipeline,
    gemv_q6k_icb_pipeline: gpu::Pipeline,
    buffers: HashMap<u64, gpu::Buffer<f32>>,
    /// Original quantized format of weights that were CPU-dequantized into
    /// `buffers` because Metal has no native kernel for them. Used to pick
    /// the format-specific fused expert fallback without mistaking an
    /// arbitrary f32 upload for one.
    dequantized_formats: HashMap<u64, inkwell_gguf::GgmlType>,
    /// Whether this backend routes to the llama.cpp-derived GEMV kernels
    /// instead of the ones this crate grew on its own. **Default `false`.**
    /// Set with [`MetalBackend::set_llamacpp_kernels`], read at dispatch time
    /// and never cached, so a caller can flip it between runs.
    llamacpp_kernels: bool,
    moe_graph: Option<moe_graph::Pipelines>,
    /// Reused scalar and activation buffers; see `gpu::BufferPool`. `free()`
    /// also returns freed `buffers` entries here, so any f32 activation
    /// buffer of a matching byte length becomes reusable.
    buffer_pool: gpu::BufferPool,
    /// Still-quantized weights uploaded via `upload_quantized`: raw bytes
    /// tagged with the `GgmlType` they hold, dequantized on the fly inside
    /// the matching fused kernel. Disjoint from `buffers` (a handle is in
    /// exactly one of the two maps) but sharing the same `next_handle`
    /// counter, so `matvec`/`matmul` can ask "is this handle quantized, and
    /// in which format?" with one lookup.
    ///
    /// # Safety
    ///
    /// The `Arc<inkwell_core::GpuBytes>` is load-bearing. The `Buffer<u8>`
    /// wraps the caller's own page-aligned memory zero-copy via
    /// `gpu::Gpu::register_no_copy_buffer`, and Metal does not take
    /// ownership of it (`deallocator: None`). This `Arc` clone is what keeps
    /// that memory alive for as long as the map entry references the buffer;
    /// it must be dropped only together with the `Buffer<u8>`, in `free()`.
    quantized_buffers: HashMap<
        u64,
        (
            inkwell_gguf::GgmlType,
            gpu::Buffer<u8>,
            std::sync::Arc<inkwell_core::GpuBytes>,
        ),
    >,
    /// Lazily-converted `f16` copy of each `f32` buffer in `buffers`, keyed
    /// by the same handle. Populated the first time `matmul` takes the tiled
    /// path for a handle and reused afterwards; invalidated in `free`
    /// alongside the `f32` buffer. `RefCell` because
    /// `ComputeBackend::matmul` takes `&self`.
    f16_weights: RefCell<HashMap<u64, gpu::Buffer<u16>>>,
    /// One `MTLIndirectCommandBuffer` per distinct `(k_dim, [n per weight])`
    /// batch shape, built once and replayed with patched buffer bindings on
    /// every later call with that shape. Keyed by shape rather than by the
    /// bound `DeviceHandle`s, so the same ICB serves different weights of
    /// equal shape.
    icb_cache: RefCell<HashMap<(usize, Vec<usize>), gpu::IndirectCommandBuffer>>,
    /// One ICB per distinct `(GgmlType, k_dim, n, count)` expert-dispatch
    /// shape. At `seq_len == 1` every routed expert's gate/up call (and,
    /// separately, every down call) shares one shape, so `matvec_multi`
    /// patches this ICB's bindings and executes all `count` commands in a
    /// single commit and wait. Keyed by `count` as well, since the number
    /// of distinct routed experts varies per call.
    expert_icb_cache:
        RefCell<HashMap<(inkwell_gguf::GgmlType, usize, usize, usize), gpu::IndirectCommandBuffer>>,
    next_handle: u64,
    /// Persistent GPU-resident KV caches; see [`GpuKvCache`]. Keyed by
    /// `next_kv_cache_handle`, a separate ID space from `next_handle`
    /// because [`inkwell_core::KvCacheHandle`] and [`DeviceHandle`] are
    /// distinct types; the two are never compared.
    kv_caches: HashMap<u64, GpuKvCache>,
    next_kv_cache_handle: u64,
    /// In-flight fused attention command buffers
    /// (`attention_block_device_cached_begin`), keyed by the token handed
    /// back to the caller. The state value owns everything the deferred
    /// wait needs to release and read back.
    pending_attn: HashMap<u64, PendingAttnState>,
    next_pending_attn: u64,
    /// When set, the fused attention block runs one command buffer per
    /// stage so each stage's GPU time can be read back separately. A
    /// diagnostic: it costs five extra command buffers per call and
    /// forfeits the deferred (asynchronous) path.
    attention_stage_profile: bool,
    /// In-flight fused-MoE command buffers
    /// (`moe_experts_fused_weighted_begin`), with the same discipline as
    /// `pending_attn`.
    pending_moe: HashMap<u64, PendingMoeState>,
    next_pending_moe: u64,
}

/// Parked state of one submitted-but-not-yet-waited fused `MoE` dispatch;
/// see [`ComputeBackend::moe_experts_fused_weighted_begin`].
struct PendingMoeState {
    cb: gpu::PendingCommandBuffer,
    f32_bufs: Vec<gpu::Buffer<f32>>,
    u32_bufs: Vec<gpu::Buffer<u32>>,
    weighted: gpu::Buffer<f32>,
}

/// Parked state of one submitted-but-not-yet-waited fused attention block;
/// see [`ComputeBackend::attention_block_device_cached_begin`].
struct PendingAttnState {
    cb: gpu::PendingCommandBuffer,
    f32_bufs: Vec<gpu::Buffer<f32>>,
    u32_bufs: Vec<gpu::Buffer<u32>>,
    oproj_output: gpu::Buffer<f32>,
    cache_id: u64,
    end: usize,
}

impl Default for MetalBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalBackend {
    /// Routes this backend's GEMVs to the llama.cpp-derived kernels
    /// (`gemv_*_llamacpp_*`) instead of the ones this crate grew.
    ///
    /// **Off by default, and deliberately per-instance rather than per
    /// process.** The ported kernels are substantially faster — measured
    /// 2.3x to 10.9x on isolated weight-read bandwidth, and -24.7% on
    /// Inkling's end-to-end decode — but they reassociate the dot product's
    /// summation order. That is not a correctness bug; it is a float-order
    /// difference of the kind that only shows up where an argmax is nearly
    /// tied. On Inkling it changes nothing observable (continuations
    /// identical). On North-Mini it flipped the generated text on one of
    /// four benchmark prompts, and this project's rule is that no
    /// optimization may change output at any speed.
    ///
    /// So the choice belongs to whoever knows which model is loaded, not to
    /// an environment variable and not to this crate. A default
    /// `MetalBackend` is the bit-stable one; a caller that has established
    /// its model tolerates the reassociation opts in here.
    pub fn set_llamacpp_kernels(&mut self, enabled: bool) {
        self.llamacpp_kernels = enabled;
    }

    /// Enable the bounded resident-expert command graph experiment.
    /// Disabled by default; the caller still decides whether weights fit its cache.
    pub fn set_moe_command_graph(&mut self, enabled: bool) {
        if enabled && self.moe_graph.is_none() {
            self.moe_graph = Some(moe_graph::Pipelines::new(&self.gpu));
        } else if !enabled {
            self.moe_graph = None;
        }
    }

    /// Whether [`Self::set_llamacpp_kernels`] is on for this backend.
    #[must_use]
    pub fn llamacpp_kernels(&self) -> bool {
        self.llamacpp_kernels
    }
}

// SAFETY: `ProtocolObject<dyn MTLBuffer>` is not `Send` by default, since
// Objective-C objects are thread-local under the runtime's reference model.
// Apple documents `MTLBuffer` as thread-safe, and this backend is a single
// mutable owner of its buffers. `ComputeBackend: Send` requires the impl;
// the contract is honoured by never sharing a `MetalBackend` across threads
// concurrently.
unsafe impl Send for MetalBackend {}

impl MetalBackend {
    #[must_use]
    // One `let` per compute pipeline, then one struct literal naming them
    // all. Splitting it would only move the list somewhere else.
    #[allow(clippy::too_many_lines)]
    pub fn new() -> Self {
        let gpu = gpu::Gpu::new(KERNEL_SOURCE);
        let gemv_pipeline = gpu.pipeline("gemv_f32");
        let gemm_batch_pipeline = gpu.pipeline("gemm_batch_f32");
        let gemm_tiled_pipeline = gpu.pipeline_icb("gemm_tiled_f16");
        let gemv_q2k_pipeline = gpu.pipeline("gemv_q2k_fused");
        let gemm_batch_q2k_pipeline = gpu.pipeline("gemm_batch_q2k_fused");
        let gemv_q3k_pipeline = gpu.pipeline("gemv_q3k_fused");
        let gemm_batch_q3k_pipeline = gpu.pipeline("gemm_batch_q3k_fused");
        let gemv_q4k_pipeline = gpu.pipeline("gemv_q4k_fused");
        let gemm_batch_q4k_pipeline = gpu.pipeline("gemm_batch_q4k_fused");
        let gemv_q5k_pipeline = gpu.pipeline("gemv_q5k_fused");
        let gemm_batch_q5k_pipeline = gpu.pipeline("gemm_batch_q5k_fused");
        // Named `q8zero`, not `q80`: clippy's `similar_names` reads the
        // latter as a near-duplicate of `q2k`/`q3k` and so on.
        let gemv_q8zero_pipeline = gpu.pipeline("gemv_q8_0_fused");
        let gemm_batch_q8zero_pipeline = gpu.pipeline("gemm_batch_q8_0_fused");
        let gemv_q6k_pipeline = gpu.pipeline("gemv_q6k_fused");
        let gemv_q6k_llamacpp_pipeline = gpu.pipeline("gemv_q6k_llamacpp_r2");
        let gemv_q6k_llamacpp_grouped4_pipeline = gpu.pipeline("gemv_q6k_llamacpp_grouped4");
        let gemv_q8zero_llamacpp_grouped4_pipeline = gpu.pipeline("gemv_q8_0_llamacpp_grouped4");
        let gemv_q8zero_llamacpp_pipeline = gpu.pipeline("gemv_q8_0_llamacpp_r2");
        let gemm_batch_q6k_pipeline = gpu.pipeline("gemm_batch_q6k_fused");
        let gemv_q5k_grouped4_simd_pipeline = gpu.pipeline("gemv_q5k_grouped4_simd");
        let gemv_q6k_grouped4_simd_pipeline = gpu.pipeline("gemv_q6k_grouped4_simd");
        let gemv_q8zero_grouped4_simd_pipeline = gpu.pipeline("gemv_q8_0_grouped4_simd");
        let gemv_iq2xxs_pipeline = gpu.pipeline("gemv_iq2xxs_fused");
        let gemm_batch_iq2xxs_pipeline = gpu.pipeline("gemm_batch_iq2xxs_fused");
        let gemv_iq2xxs_grouped8_pipeline = gpu.pipeline("gemv_iq2xxs_grouped8");
        let gemv_iq2xxs_grouped8_multix_pipeline = gpu.pipeline("gemv_iq2xxs_grouped8_multix");
        let gemv_iq3xxs_pipeline = gpu.pipeline("gemv_iq3xxs_fused");
        let gemv_iq3xxs_grouped8_multix_pipeline = gpu.pipeline("gemv_iq3xxs_grouped8_multix");
        let gemv_iq4xs_grouped8_multix_pipeline = gpu.pipeline("gemv_iq4xs_grouped8_multix");
        let gemv_iq4xs_llamacpp_multix_pipeline =
            gpu.pipeline("gemv_iq4xs_llamacpp_grouped8_multix_r4");
        let gemv_iq3xxs_llamacpp_multix_pipeline =
            gpu.pipeline("gemv_iq3xxs_llamacpp_grouped8_multix");
        let gemv_iq4xs_pipeline = gpu.pipeline("gemv_iq4xs_fused");
        let gemv_iq1s_pipeline = gpu.pipeline("gemv_iq1s_fused");
        let gemv_iq1s_grouped8_multix_simd_pipeline =
            gpu.pipeline("gemv_iq1s_grouped8_multix_simd");
        let gemv_iq1s_llamacpp_multix_pipeline =
            gpu.pipeline("gemv_iq1s_llamacpp_r4_staged_multix");
        let gemv_iq1s_grouped8_simd_pipeline = gpu.pipeline("gemv_iq1s_grouped8_simd");
        let gemv_iq1s_llamacpp_pipeline = gpu.pipeline("gemv_iq1s_llamacpp_r4_staged");
        let gemv_iq2s_grouped8_pipeline = gpu.pipeline("gemv_iq2s_grouped8");
        let gemv_iq2xxs_grouped8_simd_pipeline = gpu.pipeline("gemv_iq2xxs_grouped8_simd");
        let gemv_iq2xxs_llamacpp_grouped8_pipeline = gpu.pipeline("gemv_iq2xxs_llamacpp_grouped8");
        let gemv_iq3xxs_grouped8_multix_simd_pipeline =
            gpu.pipeline("gemv_iq3xxs_grouped8_multix_simd");
        let gemm_batch_q5k_simd_pipeline = gpu.pipeline("gemm_batch_q5k_fused_simd");
        let gemv_q5k_llamacpp_pipeline = gpu.pipeline("gemv_q5k_llamacpp_r4");
        let gemv_q5k_llamacpp_grouped4_pipeline = gpu.pipeline("gemv_q5k_llamacpp_grouped4");
        let gemv_q5k_llamacpp_mr_pipelines = [
            gpu.pipeline("gemv_q5k_llamacpp_mr1"),
            gpu.pipeline("gemv_q5k_llamacpp_mr2"),
            gpu.pipeline("gemv_q5k_llamacpp_mr3"),
            gpu.pipeline("gemv_q5k_llamacpp_mr4"),
            gpu.pipeline("gemv_q5k_llamacpp_mr5"),
        ];
        let gemv_q6k_llamacpp_mr_pipelines = [
            gpu.pipeline("gemv_q6k_llamacpp_mr1"),
            gpu.pipeline("gemv_q6k_llamacpp_mr2"),
            gpu.pipeline("gemv_q6k_llamacpp_mr3"),
            gpu.pipeline("gemv_q6k_llamacpp_mr4"),
            gpu.pipeline("gemv_q6k_llamacpp_mr5"),
        ];
        let gemv_q8zero_llamacpp_mr_pipelines = [
            gpu.pipeline("gemv_q8_0_llamacpp_mr1"),
            gpu.pipeline("gemv_q8_0_llamacpp_mr2"),
            gpu.pipeline("gemv_q8_0_llamacpp_mr3"),
            gpu.pipeline("gemv_q8_0_llamacpp_mr4"),
            gpu.pipeline("gemv_q8_0_llamacpp_mr5"),
        ];
        let bandwidth_floor_q5k_pipeline = gpu.pipeline("bandwidth_floor_q5k");
        let bandwidth_floor_iq2xxs_pipeline = gpu.pipeline("bandwidth_floor_iq2xxs");
        let gemm_qkv_q5k_simd_pipeline = gpu.pipeline("gemm_qkv_q5k_fused_simd");
        let gemv_qkv_q5k_llamacpp_pipeline = gpu.pipeline("gemv_qkv_q5k_llamacpp_r4");
        let causal_self_attention_int8kv_pipeline =
            gpu.pipeline("causal_self_attention_int8kv_fused");
        let causal_self_attention_int8kv_decode_splitk_pipeline =
            gpu.pipeline("causal_self_attention_int8kv_decode_splitk");
        let causal_self_attention_int8kv_decode_reduce_pipeline =
            gpu.pipeline("causal_self_attention_int8kv_decode_reduce");
        let rope_at_pipeline = gpu.pipeline("rope_at");
        let kv_quantize_append_pipeline = gpu.pipeline("kv_quantize_append");
        let swiglu_pipeline = gpu.pipeline("swiglu_f32");
        let rms_norm_pipeline = gpu.pipeline("rms_norm_f32");
        let add_pipeline = gpu.pipeline("add_f32");
        let weighted_sum_experts_pipeline = gpu.pipeline("weighted_sum_experts_f32");
        let gemv_q2k_icb_pipeline = gpu.pipeline_icb("gemv_q2k_fused");
        let gemv_q3k_icb_pipeline = gpu.pipeline_icb("gemv_q3k_fused");
        let gemv_q6k_icb_pipeline = gpu.pipeline_icb("gemv_q6k_fused");
        Self {
            gpu,
            gemv_pipeline,
            gemm_batch_pipeline,
            gemm_tiled_pipeline,
            gemv_q2k_pipeline,
            gemm_batch_q2k_pipeline,
            gemv_q3k_pipeline,
            gemm_batch_q3k_pipeline,
            gemv_q4k_pipeline,
            gemm_batch_q4k_pipeline,
            gemv_q5k_pipeline,
            gemm_batch_q5k_pipeline,
            gemv_q8zero_pipeline,
            gemm_batch_q8zero_pipeline,
            gemv_q6k_pipeline,
            gemv_q6k_llamacpp_pipeline,
            gemv_q6k_llamacpp_grouped4_pipeline,
            gemv_q8zero_llamacpp_grouped4_pipeline,
            gemv_q8zero_llamacpp_pipeline,
            gemm_batch_q6k_pipeline,
            gemv_q5k_grouped4_simd_pipeline,
            gemv_q6k_grouped4_simd_pipeline,
            gemv_q8zero_grouped4_simd_pipeline,
            gemv_iq2xxs_pipeline,
            gemm_batch_iq2xxs_pipeline,
            gemv_iq2xxs_grouped8_pipeline,
            gemv_iq2xxs_grouped8_multix_pipeline,
            gemv_iq3xxs_pipeline,
            gemv_iq3xxs_grouped8_multix_pipeline,
            gemv_iq4xs_grouped8_multix_pipeline,
            gemv_iq4xs_llamacpp_multix_pipeline,
            gemv_iq3xxs_llamacpp_multix_pipeline,
            gemv_iq4xs_pipeline,
            gemv_iq1s_pipeline,
            gemv_iq1s_grouped8_simd_pipeline,
            gemv_iq1s_grouped8_multix_simd_pipeline,
            gemv_iq1s_llamacpp_multix_pipeline,
            gemv_iq1s_llamacpp_pipeline,
            gemv_iq2s_grouped8_pipeline,
            gemv_iq2xxs_grouped8_simd_pipeline,
            gemv_iq2xxs_llamacpp_grouped8_pipeline,
            gemv_iq3xxs_grouped8_multix_simd_pipeline,
            gemm_batch_q5k_simd_pipeline,
            gemv_q5k_llamacpp_pipeline,
            gemv_q5k_llamacpp_grouped4_pipeline,
            gemv_q5k_llamacpp_mr_pipelines,
            gemv_q6k_llamacpp_mr_pipelines,
            gemv_q8zero_llamacpp_mr_pipelines,
            bandwidth_floor_q5k_pipeline,
            bandwidth_floor_iq2xxs_pipeline,
            gemm_qkv_q5k_simd_pipeline,
            gemv_qkv_q5k_llamacpp_pipeline,
            causal_self_attention_int8kv_pipeline,
            causal_self_attention_int8kv_decode_splitk_pipeline,
            causal_self_attention_int8kv_decode_reduce_pipeline,
            rope_at_pipeline,
            kv_quantize_append_pipeline,
            swiglu_pipeline,
            rms_norm_pipeline,
            add_pipeline,
            weighted_sum_experts_pipeline,
            gemv_q2k_icb_pipeline,
            gemv_q3k_icb_pipeline,
            gemv_q6k_icb_pipeline,
            buffers: HashMap::new(),
            dequantized_formats: HashMap::new(),
            // Off by default: the bit-stable kernels. See
            // `MetalBackend::set_llamacpp_kernels`.
            llamacpp_kernels: false,
            moe_graph: None,
            buffer_pool: gpu::BufferPool::default(),
            quantized_buffers: HashMap::new(),
            f16_weights: RefCell::new(HashMap::new()),
            icb_cache: RefCell::new(HashMap::new()),
            expert_icb_cache: RefCell::new(HashMap::new()),
            next_handle: 0,
            kv_caches: HashMap::new(),
            next_kv_cache_handle: 0,
            pending_attn: HashMap::new(),
            next_pending_attn: 0,
            attention_stage_profile: std::env::var_os("INKWELL_ATTN_STAGE_PROFILE").is_some(),
            pending_moe: HashMap::new(),
            next_pending_moe: 0,
        }
    }

    /// Number of distinct `(GgmlType, k_dim, n, count)` shapes currently
    /// holding a persistent ICB in `expert_icb_cache`.
    ///
    /// Exposed so tests can assert the cache stays bounded across a
    /// generation session rather than growing per token.
    #[must_use]
    pub fn expert_icb_cache_len(&self) -> usize {
        self.expert_icb_cache.borrow().len()
    }
}

#[cfg(test)]
mod tests;
