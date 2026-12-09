// Fused IQ4_XS dequant + GEMV. Ported field-for-field from
// `inkwell_gguf::dequant::dequantize_iq4_xs`, itself from GGML's
// `dequantize_row_iq4_xs`, following the same approach as the
// IQ2_XXS/IQ3_XXS kernels alongside it.
//
// Layout per 256-element block (136 bytes): d (f16), scales_h (u16),
// scales_l (4 bytes), qs (128 bytes). Each 32-element sub-block ib takes a
// 6-bit scale split across scales_l (low nibble) and scales_h (2 bits),
// biased by -32. The 16 qs bytes of a sub-block hold the low nibbles of
// the first 16 values and the high nibbles of the next 16 — they are not
// interleaved per byte.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define BLOCK_IQ4_XS_SIZE 136u

constant char kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// One `x` per weight matrix (the MoE down-projection's shape: each routed
// expert multiplies its own SwiGLU output), up to 8 bound directly and
// computed in one dispatch, as in `gemv_iq3xxs_grouped8_multix`.
kernel void gemv_iq4xs_grouped8_multix(device const float* x0 [[buffer(0)]],
                                       device const float* x1 [[buffer(1)]],
                                       device const float* x2 [[buffer(2)]],
                                       device const float* x3 [[buffer(3)]],
                                       device const float* x4 [[buffer(4)]],
                                       device const float* x5 [[buffer(5)]],
                                       device const float* x6 [[buffer(6)]],
                                       device const float* x7 [[buffer(7)]],
                                       device const uchar* w0 [[buffer(8)]],
                                       device const uchar* w1 [[buffer(9)]],
                                       device const uchar* w2 [[buffer(10)]],
                                       device const uchar* w3 [[buffer(11)]],
                                       device const uchar* w4 [[buffer(12)]],
                                       device const uchar* w5 [[buffer(13)]],
                                       device const uchar* w6 [[buffer(14)]],
                                       device const uchar* w7 [[buffer(15)]],
                                       device float* y [[buffer(16)]],
                                       constant uint& k_dim [[buffer(17)]],
                                       constant uint& n_total [[buffer(18)]],
                                       constant uint& count [[buffer(19)]],
                                       uint2 gid [[thread_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint2 tg_dims [[threads_per_threadgroup]]) {
    // Staged for the same reason as the IQ2/IQ3 kernels: divergent
    // indexing into `constant` space serializes on Apple GPUs.
    threadgroup char kvals_s[16];
    uint tg_size = tg_dims.x * tg_dims.y;
    for (uint i = tid; i < 16; i += tg_size) {
        kvals_s[i] = kvalues_iq4nl[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = gid.x;
    uint e = gid.y;
    if (n >= n_total || e >= count) {
        return;
    }
    device const float* x =
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;
    device const uchar* w_iq4xs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq4xs + (ulong)n * (ulong)nb * BLOCK_IQ4_XS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ4_XS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        ushort scales_h = ushort(block[2]) | (ushort(block[3]) << 8);
        device const uchar* scales_l = block + 4;
        device const uchar* qs = block + 8;

        for (uint ib = 0; ib < QK_K / 32; ib++) {
            uchar ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
            uchar ls_high = uchar((scales_h >> (2 * ib)) & 3);
            int ls = int(ls_low | (ls_high << 4));
            float dl = d * float(ls - 32);

            device const uchar* q = qs + ib * 16;
            for (uint j = 0; j < 16; j++) {
                acc += x[k] * (dl * float(kvals_s[q[j] & 0xF]));
                k++;
            }
            for (uint j = 0; j < 16; j++) {
                acc += x[k] * (dl * float(kvals_s[q[j] >> 4]));
                k++;
            }
        }
    }
    y[e * n_total + n] = acc;
}

// Single weight matrix against a single `x`: the shape `matvec`/`matmul`
// need on any path that is not the 8-expert grouped dispatch.
kernel void gemv_iq4xs_fused(device const float* x [[buffer(0)]],
                             device const uchar* w [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant uint& k_dim [[buffer(3)]],
                             constant uint& n_total [[buffer(4)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tg_size [[threads_per_threadgroup]]) {
    threadgroup char kvals_s[16];
    for (uint i = tid; i < 16; i += tg_size) {
        kvals_s[i] = kvalues_iq4nl[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = gid;
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w + (ulong)n * (ulong)nb * BLOCK_IQ4_XS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ4_XS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        ushort scales_h = ushort(block[2]) | (ushort(block[3]) << 8);
        device const uchar* scales_l = block + 4;
        device const uchar* qs = block + 8;

        for (uint ib = 0; ib < QK_K / 32; ib++) {
            uchar ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
            uchar ls_high = uchar((scales_h >> (2 * ib)) & 3);
            float dl = d * float(int(ls_low | (ls_high << 4)) - 32);
            device const uchar* q = qs + ib * 16;
            for (uint j = 0; j < 16; j++) {
                acc += x[k] * (dl * float(kvals_s[q[j] & 0xF]));
                k++;
            }
            for (uint j = 0; j < 16; j++) {
                acc += x[k] * (dl * float(kvals_s[q[j] >> 4]));
                k++;
            }
        }
    }
    y[n] = acc;
}

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_iq4_xs_f32_impl`, rewritten against our grouped-8 `multix`
// ABI (eight `x` buffers and eight weight buffers, one per routed expert;
// same buffer slots and `y[e * n_total + n]` layout as
// `gemv_iq4xs_grouped8_multix`, so the two can be benchmarked at an identical
// dispatch shape).
//
// The kernel this replaces is one thread per output row walking the whole row
// serially — the only routed-path kernel with no SIMD-cooperative variant at
// all, which is why it measured 22.1 GB/s against `IQ3_XXS`'s 188.0 in
// `diagnostic_routed_down_projection_baseline`. Two changes, then:
//
//  1. A simdgroup cooperates on `NR0` rows instead of one thread owning one
//     row. Lanes split as 2 super-blocks x 8 sub-blocks x 2 halves, so a
//     32-lane simdgroup covers two whole 256-element super-blocks per
//     iteration and reduces with `simd_sum`.
//  2. Activations stage into registers as `float4`s once per super-block and
//     serve all `NR0` rows, and the 4-bit unpack goes through the packed
//     `0x0f0f0f0f` mask trick — four nibbles per mask op rather than a shift
//     and mask per element.
//
// The 16-entry `kvalues_iq4nl` table is staged into threadgroup memory as
// `float`, as it already was here and as llama.cpp does: divergent indexing
// into `constant` space serializes on Apple GPUs, and this table is indexed
// by data.
#define GEMV_IQ4XS_LLAMACPP_BODY(NR0)                                             \
    threadgroup float kvals_s[16];                                                \
    uint tid = sgid * 32 + lane;                                                  \
    uint tg_size = sgs_per_tg * 32;                                               \
    for (uint i = tid; i < 16; i += tg_size) {                                    \
        kvals_s[i] = float(kvalues_iq4nl[i]);                                     \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                              \
                                                                                  \
    uint row0 = (tgid.x * sgs_per_tg + sgid) * NR0;                               \
    uint e = tgid.y;                                                              \
    if (row0 >= n_total || e >= count) {                                          \
        return;                                                                   \
    }                                                                             \
    device const float* x =                                                       \
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :                   \
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;                             \
    device const uchar* w =                                                       \
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :                   \
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;                             \
                                                                                  \
    uint nb = k_dim / QK_K;                                                       \
    uint row_bytes = nb * BLOCK_IQ4_XS_SIZE;                                      \
                                                                                  \
    const ushort ix = lane / 16;  /* which of the 2 super-blocks */               \
    const ushort it = lane % 16;                                                  \
    const ushort ib = it / 2;     /* which 32-element sub-block */                \
    const ushort il = it % 2;     /* which 8-byte half of it */                   \
                                                                                  \
    float4 yl[4];                                                                 \
    float sumf[NR0];                                                              \
    for (uint r = 0; r < NR0; r++) {                                              \
        sumf[r] = 0.0;                                                            \
    }                                                                             \
                                                                                  \
    uint aux32[2];                                                                \
    thread const uchar* q8 = (thread const uchar*)aux32;                          \
                                                                                  \
    device const float* yb =                                                      \
        x + (uint)ix * QK_K + (uint)ib * 32 + (uint)il * 8;                       \
                                                                                  \
    for (uint ibl = ix; ibl < nb; ibl += 2) {                                     \
        device const float4* y4 = (device const float4*)yb;                       \
        /* Low nibbles feed elements [0,8), high nibbles elements [16,24) of  */  \
        /* this half, hence the 0/4/1/5 pick rather than 0/1/2/3.             */  \
        yl[0] = y4[0];                                                            \
        yl[1] = y4[4];                                                            \
        yl[2] = y4[1];                                                            \
        yl[3] = y4[5];                                                            \
                                                                                  \
        device const uchar* blk =                                                 \
            w + (ulong)row0 * (ulong)row_bytes + (ulong)ibl * BLOCK_IQ4_XS_SIZE;  \
        for (uint r = 0; r < NR0; r++) {                                          \
            /* Tail guard: `n_total` need not divide the tiling. */               \
            if (row0 + r >= n_total) {                                            \
                break;                                                            \
            }                                                                     \
            device const uint* q4 =                                               \
                (device const uint*)(blk + 8 + 16 * (uint)ib + 8 * (uint)il);     \
                                                                                  \
            float4 acc1 = float4(0.0);                                            \
            float4 acc2 = float4(0.0);                                            \
                                                                                  \
            aux32[0] = q4[0] & 0x0f0f0f0f;                                        \
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;                                 \
            acc1 += yl[0] * float4(kvals_s[q8[0]], kvals_s[q8[1]],                \
                                   kvals_s[q8[2]], kvals_s[q8[3]]);               \
            acc2 += yl[1] * float4(kvals_s[q8[4]], kvals_s[q8[5]],                \
                                   kvals_s[q8[6]], kvals_s[q8[7]]);               \
                                                                                  \
            aux32[0] = q4[1] & 0x0f0f0f0f;                                        \
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;                                 \
            acc1 += yl[2] * float4(kvals_s[q8[0]], kvals_s[q8[1]],                \
                                   kvals_s[q8[2]], kvals_s[q8[3]]);               \
            acc2 += yl[3] * float4(kvals_s[q8[4]], kvals_s[q8[5]],                \
                                   kvals_s[q8[6]], kvals_s[q8[7]]);               \
                                                                                  \
            acc1 += acc2;                                                         \
                                                                                  \
            ushort scales_h = ushort(blk[2]) | (ushort(blk[3]) << 8);             \
            int ls = int(((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) |            \
                         (((scales_h >> (2 * ib)) & 3) << 4)) -                   \
                     32;                                                          \
            ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);               \
            sumf[r] += float(as_type<half>(d_bits)) * float(ls) *                 \
                       (acc1[0] + acc1[1] + acc1[2] + acc1[3]);                   \
                                                                                  \
            blk += row_bytes;                                                     \
        }                                                                         \
                                                                                  \
        yb += 2 * QK_K;                                                           \
    }                                                                             \
                                                                                  \
    for (uint r = 0; r < NR0; r++) {                                              \
        if (row0 + r >= n_total) {                                                \
            break;                                                                \
        }                                                                         \
        float total = simd_sum(sumf[r]);                                          \
        if (lane == 0) {                                                          \
            y[e * n_total + row0 + r] = total;                                    \
        }                                                                         \
    }

#define GEMV_IQ4XS_LLAMACPP_ENTRY(NAME, NR0)                                        \
    kernel void NAME(device const float* x0 [[buffer(0)]],                          \
                     device const float* x1 [[buffer(1)]],                          \
                     device const float* x2 [[buffer(2)]],                          \
                     device const float* x3 [[buffer(3)]],                          \
                     device const float* x4 [[buffer(4)]],                          \
                     device const float* x5 [[buffer(5)]],                          \
                     device const float* x6 [[buffer(6)]],                          \
                     device const float* x7 [[buffer(7)]],                          \
                     device const uchar* w0 [[buffer(8)]],                          \
                     device const uchar* w1 [[buffer(9)]],                          \
                     device const uchar* w2 [[buffer(10)]],                         \
                     device const uchar* w3 [[buffer(11)]],                         \
                     device const uchar* w4 [[buffer(12)]],                         \
                     device const uchar* w5 [[buffer(13)]],                         \
                     device const uchar* w6 [[buffer(14)]],                         \
                     device const uchar* w7 [[buffer(15)]],                         \
                     device float* y [[buffer(16)]],                                \
                     constant uint& k_dim [[buffer(17)]],                           \
                     constant uint& n_total [[buffer(18)]],                         \
                     constant uint& count [[buffer(19)]],                           \
                     uint3 tgid [[threadgroup_position_in_grid]],                   \
                     uint sgid [[simdgroup_index_in_threadgroup]],                  \
                     uint lane [[thread_index_in_simdgroup]],                       \
                     uint sgs_per_tg [[simdgroups_per_threadgroup]]) {              \
        GEMV_IQ4XS_LLAMACPP_BODY(NR0)                                               \
    }

// llama.cpp's own `N_R0_IQ4_XS` is 2; 4 is ours to test, as elsewhere.
GEMV_IQ4XS_LLAMACPP_ENTRY(gemv_iq4xs_llamacpp_grouped8_multix_r2, 2)
GEMV_IQ4XS_LLAMACPP_ENTRY(gemv_iq4xs_llamacpp_grouped8_multix_r4, 4)
