// Fused Q6_K dequant + GEMV/GEMM, same structure as the other K-quant
// kernels. Bit layout ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q6_k`, itself ported from GGML's
// `dequantize_row_q6_K`.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define BLOCK_Q6_K_SIZE 210u

inline float q6k_row_dot(device const float* x,
                          device const uchar* row,
                          uint k_dim) {
    uint nb = k_dim / QK_K;
    float acc = 0.0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q6_K_SIZE;
        device const uchar* ql = block;
        device const uchar* qh = block + 128;
        device const uchar* sc = block + 192;
        ushort d_bits = ushort(block[208]) | (ushort(block[209]) << 8);
        float d = float(as_type<half>(d_bits));
        uint base = b * QK_K;

        for (uint outer = 0; outer < 2; outer++) {
            device const uchar* ql_w = ql + outer * 64;
            device const uchar* qh_w = qh + outer * 32;
            device const uchar* sc_w = sc + outer * 8;
            uint y_base = base + outer * 128;

            for (uint l = 0; l < 32; l++) {
                uint is = l / 16;
                int q1 = int((ql_w[l] & 0xF) | ((qh_w[l] & 3) << 4)) - 32;
                int q2 = int((ql_w[l + 32] & 0xF) | (((qh_w[l] >> 2) & 3) << 4)) - 32;
                int q3 = int((ql_w[l] >> 4) | (((qh_w[l] >> 4) & 3) << 4)) - 32;
                int q4 = int((ql_w[l + 32] >> 4) | (((qh_w[l] >> 6) & 3) << 4)) - 32;

                float s0 = float(char(sc_w[is]));
                float s1 = float(char(sc_w[is + 2]));
                float s2 = float(char(sc_w[is + 4]));
                float s3 = float(char(sc_w[is + 6]));

                acc += x[y_base + l] * (d * s0 * float(q1));
                acc += x[y_base + l + 32] * (d * s1 * float(q2));
                acc += x[y_base + l + 64] * (d * s2 * float(q3));
                acc += x[y_base + l + 96] * (d * s3 * float(q4));
            }
        }
    }
    return acc;
}

kernel void gemv_q6k_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q6k [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q6k + (ulong)n * (ulong)nb * BLOCK_Q6_K_SIZE;
    y[n] = q6k_row_dot(x, row, k_dim);
}

kernel void gemm_batch_q6k_fused(device const float* x [[buffer(0)]],
                                   device const uchar* w_q6k [[buffer(1)]],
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
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q6k + (ulong)n * (ulong)nb * BLOCK_Q6_K_SIZE;
    y[row_idx * n_total + n] = q6k_row_dot(x_row, row, k_dim);
}

// The `Q6_K` twin of `gemv_q5k_grouped4_simd`: up to four expert weight
// matrices on one dispatch. One simdgroup per `(row, slot)` pair, the
// block's two 128-element halves dealt round-robin to lanes, `simd_sum`
// reduction. See that kernel for why a slot is a *virtual* expert and why
// four.
//
// `Q6_K` is the one format Inkling uses in both shared-expert roles — up
// projection in 39 layers (`Q5_K`/`Q5_K`/`Q6_K`), gate and up in layer 41
// (`Q6_K`/`Q6_K`/`Q8_0`) — so `x_stride` is what tells the two apart: 0
// when every slot reads the same hidden state, `k_dim` when each reads
// its own row of a flat `[count, k_dim]` `SwiGLU` buffer.
kernel void gemv_q6k_grouped4_simd(device const float* x [[buffer(0)]],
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
    device const uchar* w_q6k = e == 0 ? w0 : (e == 1 ? w1 : (e == 2 ? w2 : w3));
    device const float* x_row = x + (ulong)e * x_stride;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_q6k + (ulong)n * (ulong)nb * BLOCK_Q6_K_SIZE;
    uint chunks = nb * 2;

    float acc = 0.0;
    for (uint c = lane; c < chunks; c += 32) {
        uint b = c / 2;
        uint outer = c % 2;
        device const uchar* block = row + b * BLOCK_Q6_K_SIZE;
        ushort d_bits = ushort(block[208]) | (ushort(block[209]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* ql_w = block + outer * 64;
        device const uchar* qh_w = block + 128 + outer * 32;
        device const uchar* sc_w = block + 192 + outer * 8;
        uint y_base = b * QK_K + outer * 128;

        for (uint l = 0; l < 32; l++) {
            uint is = l / 16;
            int q1 = int((ql_w[l] & 0xF) | ((qh_w[l] & 3) << 4)) - 32;
            int q2 = int((ql_w[l + 32] & 0xF) | (((qh_w[l] >> 2) & 3) << 4)) - 32;
            int q3 = int((ql_w[l] >> 4) | (((qh_w[l] >> 4) & 3) << 4)) - 32;
            int q4 = int((ql_w[l + 32] >> 4) | (((qh_w[l] >> 6) & 3) << 4)) - 32;

            float s0 = float(char(sc_w[is]));
            float s1 = float(char(sc_w[is + 2]));
            float s2 = float(char(sc_w[is + 4]));
            float s3 = float(char(sc_w[is + 6]));

            acc += x_row[y_base + l] * (d * s0 * float(q1));
            acc += x_row[y_base + l + 32] * (d * s1 * float(q2));
            acc += x_row[y_base + l + 64] * (d * s2 * float(q3));
            acc += x_row[y_base + l + 96] * (d * s3 * float(q4));
        }
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        y[e * n_total + n] = total;
    }
}

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_q6_K_f32_impl`, rewritten against our buffer ABI (x, w, y,
// k_dim, n_total; row-major weights with a `nb * BLOCK_Q6_K_SIZE` row stride;
// a single column of x).
//
// Same structural changes as the `Q5_K` port in `gemv_q5k.metal`, for the
// same reasons — see the long comment there. In brief, against
// `gemm_batch_q6k_fused` above: the sub-block loop moves outside the row loop
// so 16 activations stage into registers once and serve `nr0` output rows
// instead of being re-read from device memory per element per row; the four
// 6-bit reconstructions are done with fixed masks into four independent
// accumulators rather than a dependent per-element chain; and each lane reads
// its own 4-byte slice of `qh` instead of the block's whole `qh` repeatedly.
//
// `rows == 1` only, like every kernel in this family: the grid's row axis
// carries the OUTPUT row range, leaving no batch dimension.
inline float q6k_lcpp_block_dot(device const uchar* blk,
                                thread const float* yl,
                                short q_offset_l,
                                short q_offset_h,
                                short is) {
    device const uchar* q1 = blk + q_offset_l;
    device const uchar* q2 = q1 + 32;
    device const uchar* qh = blk + 128 + q_offset_h;
    device const char* sc = (device const char*)(blk + 192) + is;
    device const half* dh = (device const half*)(blk + 208);

    const uchar kmask1 = 0x03;
    const uchar kmask2 = 0x0C;
    const uchar kmask3 = 0x30;
    const uchar kmask4 = 0xC0;

    float4 sums = float4(0.0);
    for (short l = 0; l < 4; ++l) {
        uchar h = qh[l];
        sums[0] += yl[4 * l + 0] * float(int(char((q1[l] & 0xF) | ((h & kmask1) << 4))) - 32);
        sums[1] += yl[4 * l + 1] * float(int(char((q2[l] & 0xF) | ((h & kmask2) << 2))) - 32);
        sums[2] += yl[4 * l + 2] * float(int(char((q1[l] >> 4) | (h & kmask3))) - 32);
        sums[3] += yl[4 * l + 3] * float(int(char((q2[l] >> 4) | ((h & kmask4) >> 2))) - 32);
    }

    return float(dh[0]) * (sums[0] * float(sc[0]) + sums[1] * float(sc[2]) +
                           sums[2] * float(sc[4]) + sums[3] * float(sc[6]));
}

// The lane -> (super-block, intra-block position) split: 2 super-blocks x 16
// intra-block positions, covering a super-block's 128 `ql` bytes exactly once
// between the 16 lanes that share an `ix`.
#define Q6K_LCPP_LANE_SETUP(tiisg)                  \
    const short tid = (tiisg) / 2;                  \
    const short ix = (tiisg) % 2;                   \
    const short ip = tid / 8;                       \
    const short il = tid % 8;                       \
    const short l0 = 4 * il;                        \
    const short is = 8 * ip + l0 / 16;              \
    const short y_offset = 128 * ip + l0;           \
    const short q_offset_l = 64 * ip + l0;          \
    const short q_offset_h = 32 * ip + l0

// The lane's 16 activations for one super-block. Uniform across every weight
// row a simdgroup touches, which is why staging it pays.
#define Q6K_LCPP_STAGE_Y(yy)                        \
    for (short l = 0; l < 4; ++l) {                 \
        yl[4 * l + 0] = (yy)[l + 0];                \
        yl[4 * l + 1] = (yy)[l + 32];               \
        yl[4 * l + 2] = (yy)[l + 64];               \
        yl[4 * l + 3] = (yy)[l + 96];               \
    }

// `mr` input rows per threadgroup, `mr == 1` reproducing the single-row
// kernel exactly; see the equivalent comment on `gemv_q5k_llamacpp_impl` for
// why the input row is the outer loop.
template <ushort nr0, ushort mr>
void gemv_q6k_llamacpp_impl(device const float* x,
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
    const uint nb = k_dim / QK_K;
    const uint nb01 = nb * BLOCK_Q6_K_SIZE;  // row stride in bytes
    const uint first_row = (tgpig.x * nsg + sgitg) * nr0;
    const uint first_m = row_tile * mr;
    if (first_row >= n_total || first_m >= rows) {
        return;
    }
    float sumf[nr0 * mr];
    for (ushort r = 0; r < nr0 * mr; ++r) {
        sumf[r] = 0.0;
    }

    float yl[16];
    Q6K_LCPP_LANE_SETUP(tiisg);

    // Tails by clamping, not by `break`; see the equivalent comment in
    // `gemv_q5k_llamacpp_impl` for why the loops must stay unrollable.
    for (uint i = ix; i < nb; i += 2) {
        for (ushort m = 0; m < mr; ++m) {
            const uint mm = min(first_m + m, rows - 1);
            device const float* yy =
                x + (ulong)mm * (ulong)k_dim + i * QK_K + y_offset;
            Q6K_LCPP_STAGE_Y(yy);

            for (ushort row = 0; row < nr0; ++row) {
                const uint rr = min(first_row + row, n_total - 1);
                device const uchar* blk =
                    w + (ulong)rr * (ulong)nb01 + (ulong)i * BLOCK_Q6_K_SIZE;
                sumf[row * mr + m] +=
                    q6k_lcpp_block_dot(blk, yl, q_offset_l, q_offset_h, is);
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

#define GEMV_Q6K_LLAMACPP_ENTRY(NAME, NR0)                                          \
    kernel void NAME(device const float* x [[buffer(0)]],                           \
                     device const uchar* w [[buffer(1)]],                           \
                     device float* y [[buffer(2)]],                                 \
                     constant uint& k_dim [[buffer(3)]],                            \
                     constant uint& n_total [[buffer(4)]],                          \
                     uint3 tgpig [[threadgroup_position_in_grid]],                  \
                     ushort tiisg [[thread_index_in_simdgroup]],                    \
                     ushort sgitg [[simdgroup_index_in_threadgroup]],               \
                     ushort nsg [[simdgroups_per_threadgroup]]) {                   \
        gemv_q6k_llamacpp_impl<NR0, 1>(x, w, y, k_dim, n_total, 1, 0, tgpig,        \
                                       tiisg, sgitg, nsg);                          \
    }

// Multi-row entry points; see `GEMV_Q5K_LLAMACPP_MR_ENTRY` for the one ABI
// difference from the single-row form (`rows` at buffer(5)).
#define GEMV_Q6K_LLAMACPP_MR_ENTRY(NAME, NR0, MR)                                   \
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
        gemv_q6k_llamacpp_impl<NR0, MR>(x, w, y, k_dim, n_total, rows, tgpig.y,     \
                                        tgpig, tiisg, sgitg, nsg);                  \
    }

// llama.cpp's own `N_R0_Q6_K` is 2; `_r4` matches the rest of this family and
// is what production routes to. `_r1`/`_r2` exist for the diagnostic.
GEMV_Q6K_LLAMACPP_ENTRY(gemv_q6k_llamacpp_r1, 1)
GEMV_Q6K_LLAMACPP_ENTRY(gemv_q6k_llamacpp_r2, 2)
GEMV_Q6K_LLAMACPP_ENTRY(gemv_q6k_llamacpp_r4, 4)

// Small-batch variants; `nr0 = 2` for the same measured reason the
// single-matrix entry point uses `_r2`. All five exist for the diagnostic;
// the routed tile per `rows` is `MetalBackend::lcpp_multirow_tile`. See
// `gemv_q5k.metal` for what `mr1` means.
GEMV_Q6K_LLAMACPP_MR_ENTRY(gemv_q6k_llamacpp_mr1, 2, 1)
GEMV_Q6K_LLAMACPP_MR_ENTRY(gemv_q6k_llamacpp_mr2, 2, 2)
GEMV_Q6K_LLAMACPP_MR_ENTRY(gemv_q6k_llamacpp_mr3, 2, 3)
GEMV_Q6K_LLAMACPP_MR_ENTRY(gemv_q6k_llamacpp_mr4, 2, 4)
GEMV_Q6K_LLAMACPP_MR_ENTRY(gemv_q6k_llamacpp_mr5, 2, 5)

// Grouped counterpart of `gemv_q6k_llamacpp_r2`, replacing
// `gemv_q6k_grouped4_simd` on the shared-expert path. Our grouped-4 ABI
// unchanged; see `gemv_q5k_llamacpp_grouped4` for the slot/staging note.
// `nr0 = 2` here for the same measured reason the single-matrix Q6_K entry
// point uses `_r2`.
kernel void gemv_q6k_llamacpp_grouped4(device const float* x [[buffer(0)]],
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
    gemv_q6k_llamacpp_impl<2, 1>(x + (ulong)e * (ulong)x_stride, w,
                                 y + (ulong)e * (ulong)n_total, k_dim, n_total, 1,
                                 0, tgpig, tiisg, sgitg, nsg);
}
