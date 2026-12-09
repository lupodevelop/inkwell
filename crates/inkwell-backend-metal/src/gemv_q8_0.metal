// Fused Q8_0 dequant + GEMV/GEMM: the simplest layout in the format family
// — one fp16 scale per 32-element block and one signed 8-bit quant per
// weight, `y[j] = d * qs[j]`. Ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q8_0`, itself ported from GGML's
// `dequantize_row_q8_0` (`ggml-quants.c`; block layout from
// `ggml-common.h`'s `block_q8_0`).
//
// Without this kernel `upload_quantized` had to dequantize Q8_0 to `f32`
// on the CPU, which for Inkling's 42 `attn_r` [4096,512] matrices plus one
// `ffn_down_shexp` is ~419 MB of device `f32` standing in for ~111 MB of
// packed bytes — memory the byte accounting could not see.
#include <metal_stdlib>
using namespace metal;

#define QK8_0 32u
#define BLOCK_Q8_0_SIZE 34u  // 2 (d, fp16) + 32 (qs, int8)

inline float q8_0_row_dot(device const float* x,
                          device const uchar* row,
                          uint k_dim) {
    uint nb = k_dim / QK8_0;
    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q8_0_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;
        for (uint j = 0; j < QK8_0; j++) {
            // GGML's `qs` is `int8_t`: reinterpret the raw byte as signed
            // (a bitcast, not a value conversion) before scaling, exactly
            // as the Rust dequant does with `byte as i8`.
            acc += x[k] * (d * float(as_type<char>(qs[j])));
            k++;
        }
    }
    return acc;
}

// One thread per output row `n`. `w_q8_0` is the tensor's raw Q8_0 bytes,
// row `n` starting at `w_q8_0 + n * (k_dim / QK8_0) * BLOCK_Q8_0_SIZE` —
// the same row-major convention as `gemv_q5k_fused`. `k_dim` must be a
// multiple of `QK8_0`.
kernel void gemv_q8_0_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q8_0 [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK8_0;
    device const uchar* row = w_q8_0 + (ulong)n * (ulong)nb * BLOCK_Q8_0_SIZE;
    y[n] = q8_0_row_dot(x, row, k_dim);
}

// Batched form: `x` is `[rows, k_dim]`, `y` is `[rows, n_total]` — same
// grouping as `gemm_batch_q5k_fused`.
kernel void gemm_batch_q8_0_fused(device const float* x [[buffer(0)]],
                                  device const uchar* w_q8_0 [[buffer(1)]],
                                  device float* y [[buffer(2)]],
                                  constant uint& k_dim [[buffer(3)]],
                                  constant uint& n_total [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.x;
    uint row_idx = gid.y;
    if (n >= n_total) {
        return;
    }
    device const float* x_row = x + (ulong)row_idx * k_dim;
    uint nb = k_dim / QK8_0;
    device const uchar* row = w_q8_0 + (ulong)n * (ulong)nb * BLOCK_Q8_0_SIZE;
    y[row_idx * n_total + n] = q8_0_row_dot(x_row, row, k_dim);
}

// The down-projection half of layer 41's grouped shared-expert triple
// (`Q6_K`/`Q6_K`/`Q8_0`): up to four expert weight matrices on one dispatch,
// each slot reading its OWN input row. `x` is the flat `[count, k_dim]`
// `SwiGLU` output and `x_stride` is `k_dim`, so slot `e` starts at
// `e * k_dim` — the same buffer the grouped `SwiGLU` wrote, with no extra
// bindings or byte offsets. `x_stride` 0 would make it a gate/up kernel,
// as in `gemv_q5k_grouped4_simd`.
//
// Only ever runs at `count == 2` today (down is one matrix per real expert,
// and unlike gate/up there is no second projection of the same format to
// pack alongside it); the spare slots take a duplicate binding. It is
// grouped4 rather than grouped2 so all three shared-expert kernels keep one
// binding layout.
//
// One simdgroup per `(row, slot)` pair, 32-element blocks dealt
// round-robin to lanes, `simd_sum` reduction.
kernel void gemv_q8_0_grouped4_simd(device const float* x [[buffer(0)]],
                                    device const uchar* w0 [[buffer(1)]],
                                    device const uchar* w1 [[buffer(2)]],
                                    device const uchar* w2 [[buffer(3)]],
                                    device const uchar* w3 [[buffer(4)]],
                                    device float* y [[buffer(5)]],
                                    constant uint& k_dim [[buffer(6)]],
                                    constant uint& n_total [[buffer(7)]],
                                    constant uint& count [[buffer(8)]],
                                    constant uint& x_stride [[buffer(9)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint sgid [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    uint n = tgid.x * sgs_per_tg + sgid;
    uint e = tgid.y;
    if (n >= n_total || e >= count) {
        return;
    }
    device const uchar* w_q8_0 = e == 0 ? w0 : (e == 1 ? w1 : (e == 2 ? w2 : w3));
    device const float* x_row = x + (ulong)e * x_stride;

    uint nb = k_dim / QK8_0;
    device const uchar* row = w_q8_0 + (ulong)n * (ulong)nb * BLOCK_Q8_0_SIZE;

    float acc = 0.0;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* block = row + b * BLOCK_Q8_0_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;
        uint k = b * QK8_0;
        for (uint j = 0; j < QK8_0; j++) {
            acc += x_row[k + j] * (d * float(as_type<char>(qs[j])));
        }
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        y[e * n_total + n] = total;
    }
}

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_q8_0_f32_impl`, rewritten against our buffer ABI (x, w, y,
// k_dim, n_total; row-major weights with a `nb * BLOCK_Q8_0_SIZE` row stride;
// a single column of x).
//
// Against `gemv_q8_0_grouped4_simd` above: that kernel gives each lane a
// whole 32-element block and re-reads `x` from device memory for every
// element of every row. Here each lane takes `NQ = 8` contiguous quants,
// stages the matching 8 activations into registers once, and reuses them
// across the simdgroup's `nr0` output rows — llama.cpp's own split, minus its
// `NSG` factor, which exists because its threadgroup cooperates on one row
// range and reduces across simdgroups. Ours already owns its rows per
// simdgroup, so the simdgroup stride is `NQ` blocks and the `simd_sum` at the
// end is the whole reduction.
//
// A 32-quant block is covered by 4 lanes, so the 32-lane simdgroup spans 8
// blocks per iteration.
//
// `rows == 1` only, like every kernel in this family: the grid's row axis
// carries the OUTPUT row range, leaving no batch dimension.
// One 32-quant block is covered by 4 lanes (`NQ = 8` quants each), so a
// 32-lane simdgroup spans 8 blocks per iteration.
#define Q8_0_LCPP_NQ 8
#define Q8_0_LCPP_LANE_SETUP(tiisg)                     \
    const ushort ix = (tiisg) / 4; /* block of the 8 */ \
    const ushort il = (tiisg) % 4  /* 8-quant slice  */

// `mr` input rows per threadgroup, `mr == 1` reproducing the single-row
// kernel exactly; see the equivalent comment on `gemv_q5k_llamacpp_impl` for
// why the input row is the outer loop.
template <ushort nr0, ushort mr>
void gemv_q8_0_llamacpp_impl(device const float* x,
                             device const uchar* w,
                             device float* y,
                             uint k_dim,
                             uint n_total,
                             uint rows,
                             uint row_tile,
                             uint3 tgpig,
                             ushort tiisg,
                             ushort sgitg,
                             ushort nsg) {
    const uint nb = k_dim / QK8_0;
    const uint nb01 = nb * BLOCK_Q8_0_SIZE;  // row stride in bytes
    const uint first_row = (tgpig.x * nsg + sgitg) * nr0;
    const uint first_m = row_tile * mr;
    if (first_row >= n_total || first_m >= rows) {
        return;
    }
    float sumf[nr0 * mr];
    for (ushort r = 0; r < nr0 * mr; ++r) {
        sumf[r] = 0.0;
    }

    const ushort NQ = Q8_0_LCPP_NQ;
    Q8_0_LCPP_LANE_SETUP(tiisg);

    float yl[Q8_0_LCPP_NQ];

    // Tails by clamping, not by `break`; see the equivalent comment in
    // `gemv_q5k_llamacpp_impl` for why the loops must stay unrollable.
    for (uint ib = ix; ib < nb; ib += 8) {
        for (ushort m = 0; m < mr; ++m) {
            const uint mm = min(first_m + m, rows - 1);
            device const float* yb = x + (ulong)mm * (ulong)k_dim +
                                     (uint)ib * QK8_0 + (uint)il * NQ;
            for (ushort i = 0; i < NQ; ++i) {
                yl[i] = yb[i];
            }

            for (ushort row = 0; row < nr0; ++row) {
                const uint rr = min(first_row + row, n_total - 1);
                device const uchar* blk =
                    w + (ulong)rr * (ulong)nb01 + (ulong)ib * BLOCK_Q8_0_SIZE;
                ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
                device const uchar* qs = blk + 2 + (uint)il * NQ;
                float sumq = 0.0;
                for (ushort i = 0; i < NQ; ++i) {
                    // `qs` is `int8_t`: reinterpret the raw byte as signed, a
                    // bitcast and not a value conversion, as elsewhere in this
                    // file.
                    sumq += float(as_type<char>(qs[i])) * yl[i];
                }
                sumf[row * mr + m] += sumq * float(as_type<half>(d_bits));
            }
        }
    }

    for (ushort row = 0; row < nr0; ++row) {
        for (ushort m = 0; m < mr; ++m) {
            float tot = simd_sum(sumf[row * mr + m]);
            if (tiisg == 0 && first_row + row < n_total && first_m + m < rows) {
                y[(ulong)(first_m + m) * (ulong)n_total + first_row + row] = tot;
            }
        }
    }
}

#define GEMV_Q8_0_LLAMACPP_ENTRY(NAME, NR0)                                         \
    kernel void NAME(device const float* x [[buffer(0)]],                           \
                     device const uchar* w [[buffer(1)]],                           \
                     device float* y [[buffer(2)]],                                 \
                     constant uint& k_dim [[buffer(3)]],                            \
                     constant uint& n_total [[buffer(4)]],                          \
                     uint3 tgpig [[threadgroup_position_in_grid]],                  \
                     ushort tiisg [[thread_index_in_simdgroup]],                    \
                     ushort sgitg [[simdgroup_index_in_threadgroup]],               \
                     ushort nsg [[simdgroups_per_threadgroup]]) {                   \
        gemv_q8_0_llamacpp_impl<NR0, 1>(x, w, y, k_dim, n_total, 1, 0, tgpig,       \
                                        tiisg, sgitg, nsg);                         \
    }

// Multi-row entry points; see `GEMV_Q5K_LLAMACPP_MR_ENTRY` for the one ABI
// difference from the single-row form (`rows` at buffer(5)).
#define GEMV_Q8_0_LLAMACPP_MR_ENTRY(NAME, NR0, MR)                                  \
    kernel void NAME(device const float* x [[buffer(0)]],                           \
                     device const uchar* w [[buffer(1)]],                           \
                     device float* y [[buffer(2)]],                                 \
                     constant uint& k_dim [[buffer(3)]],                            \
                     constant uint& n_total [[buffer(4)]],                          \
                     constant uint& rows [[buffer(5)]],                             \
                     uint3 tgpig [[threadgroup_position_in_grid]],                  \
                     ushort tiisg [[thread_index_in_simdgroup]],                    \
                     ushort sgitg [[simdgroup_index_in_threadgroup]],               \
                     ushort nsg [[simdgroups_per_threadgroup]]) {                   \
        gemv_q8_0_llamacpp_impl<NR0, MR>(x, w, y, k_dim, n_total, rows, tgpig.y,    \
                                         tgpig, tiisg, sgitg, nsg);                 \
    }

// llama.cpp's own `N_R0_Q8_0` is 2; 4 is ours to test, as for the K-quants.
GEMV_Q8_0_LLAMACPP_ENTRY(gemv_q8_0_llamacpp_r2, 2)
GEMV_Q8_0_LLAMACPP_ENTRY(gemv_q8_0_llamacpp_r4, 4)

// Small-batch variants; `nr0 = 2` matches llama.cpp's `N_R0_Q8_0` and the
// single-matrix entry point production routes to. All five exist for the
// diagnostic; the routed tile per `rows` is
// `MetalBackend::lcpp_multirow_tile`. See `gemv_q5k.metal` for what `mr1`
// means.
GEMV_Q8_0_LLAMACPP_MR_ENTRY(gemv_q8_0_llamacpp_mr1, 2, 1)
GEMV_Q8_0_LLAMACPP_MR_ENTRY(gemv_q8_0_llamacpp_mr2, 2, 2)
GEMV_Q8_0_LLAMACPP_MR_ENTRY(gemv_q8_0_llamacpp_mr3, 2, 3)
GEMV_Q8_0_LLAMACPP_MR_ENTRY(gemv_q8_0_llamacpp_mr4, 2, 4)
GEMV_Q8_0_LLAMACPP_MR_ENTRY(gemv_q8_0_llamacpp_mr5, 2, 5)

// Grouped counterpart, replacing `gemv_q8_0_grouped4_simd` on the
// shared-expert path. Our grouped-4 ABI unchanged; see
// `gemv_q5k_llamacpp_grouped4` for the slot/staging note. `nr0` is set at the
// value `diagnostic_gemv_bandwidth_ours_vs_llamacpp` measured best.
kernel void gemv_q8_0_llamacpp_grouped4(device const float* x [[buffer(0)]],
                                        device const uchar* w0 [[buffer(1)]],
                                        device const uchar* w1 [[buffer(2)]],
                                        device const uchar* w2 [[buffer(3)]],
                                        device const uchar* w3 [[buffer(4)]],
                                        device float* y [[buffer(5)]],
                                        constant uint& k_dim [[buffer(6)]],
                                        constant uint& n_total [[buffer(7)]],
                                        constant uint& count [[buffer(8)]],
                                        constant uint& x_stride [[buffer(9)]],
                                        uint3 tgpig [[threadgroup_position_in_grid]],
                                        ushort tiisg [[thread_index_in_simdgroup]],
                                        ushort sgitg [[simdgroup_index_in_threadgroup]],
                                        ushort nsg [[simdgroups_per_threadgroup]]) {
    uint e = tgpig.y;
    if (e >= count) {
        return;
    }
    device const uchar* w = e == 0 ? w0 : (e == 1 ? w1 : (e == 2 ? w2 : w3));
    gemv_q8_0_llamacpp_impl<2, 1>(x + (ulong)e * (ulong)x_stride, w,
                                  y + (ulong)e * (ulong)n_total, k_dim, n_total, 1,
                                  0, tgpig, tiisg, sgitg, nsg);
}
