// Fused Q5_K dequant + GEMV/GEMM: Q4_K plus one extra high bit per weight.
// Bit layout ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q5_k`, itself ported from GGML's
// `dequantize_row_q5_K`.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define K_SCALE_SIZE 12u
#define BLOCK_Q5_K_SIZE 176u  // 2 (d) + 2 (dmin) + 12 (scales) + 32 (qh) + 128 (qs)

// Same 6-bit (scale, min) unpack as Q4_K; both formats share the packing.
inline uchar2 q5k_get_scale_min(uint j, device const uchar* q) {
    if (j < 4) {
        return uchar2(q[j] & 63, q[j + 4] & 63);
    }
    return uchar2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                   (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

inline float q5k_row_dot(device const float* x,
                          device const uchar* row,
                          uint k_dim) {
    uint nb = k_dim / QK_K;
    float acc = 0.0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q5_K_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        ushort dmin_bits = ushort(block[2]) | (ushort(block[3]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));
        device const uchar* scales = block + 4;
        device const uchar* qh = block + 4 + K_SCALE_SIZE;
        device const uchar* qs = block + 4 + K_SCALE_SIZE + 32;
        uint base = b * QK_K;

        uint is = 0;
        uchar u1 = 1;
        uchar u2 = 2;
        // `qh` is not windowed by `j`: the same 32-byte array is read every
        // iteration, and only `u1`/`u2` (rotated 2 bits per iteration)
        // select which of its 4 high-bit planes the iteration uses.
        for (uint j = 0; j < QK_K; j += 64) {
            device const uchar* ql = qs + j / 2; // 32 bytes, two 4-bit halves
            uchar2 sm1 = q5k_get_scale_min(is, scales);
            uchar2 sm2 = q5k_get_scale_min(is + 1, scales);
            float d1 = d * float(sm1.x);
            float m1 = dmin * float(sm1.y);
            float d2 = d * float(sm2.x);
            float m2 = dmin * float(sm2.y);
            uint y_base = base + j;

            for (uint l = 0; l < 32; l++) {
                float hi = (qh[l] & u1) != 0 ? 16.0 : 0.0;
                acc += x[y_base + l] * (d1 * (float(ql[l] & 0xF) + hi) - m1);
            }
            for (uint l = 0; l < 32; l++) {
                float hi = (qh[l] & u2) != 0 ? 16.0 : 0.0;
                acc += x[y_base + 32 + l] * (d2 * (float(ql[l] >> 4) + hi) - m2);
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return acc;
}

kernel void gemv_q5k_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q5k [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q5k + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    y[n] = q5k_row_dot(x, row, k_dim);
}

kernel void gemm_batch_q5k_fused(device const float* x [[buffer(0)]],
                                   device const uchar* w_q5k [[buffer(1)]],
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
    device const uchar* row = w_q5k + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    y[row_idx * n_total + n] = q5k_row_dot(x_row, row, k_dim);
}

// SIMD-cooperative `gemm_batch_q5k_fused`: one simdgroup per output row with
// coalesced reads and a `simd_sum` reduction, as in
// `gemv_iq2xxs_grouped8_simd`.
//
// A Q5_K block is 256 elements processed in 4 chunks of 64. The chunk index
// carries the state the serial loop advanced (`is` and the `u1`/`u2`
// high-bit plane selectors), so here it is derived from `jj` rather than
// rotated.
kernel void gemm_batch_q5k_fused_simd(device const float* x [[buffer(0)]],
                                      device const uchar* w_q5k [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      constant uint& k_dim [[buffer(3)]],
                                      constant uint& n_total [[buffer(4)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint sgid [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    uint n = tgid.x * sgs_per_tg + sgid;
    uint row_idx = tgid.y;
    if (n >= n_total) {
        return;
    }
    device const float* x_row = x + (ulong)row_idx * k_dim;
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q5k + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    uint chunks = nb * 4;

    float acc = 0.0;
    for (uint c = lane; c < chunks; c += 32) {
        uint b = c / 4;
        uint jj = c % 4;
        device const uchar* block = row + b * BLOCK_Q5_K_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        ushort dmin_bits = ushort(block[2]) | (ushort(block[3]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));
        device const uchar* scales = block + 4;
        device const uchar* qh = block + 4 + K_SCALE_SIZE;
        device const uchar* qs = block + 4 + K_SCALE_SIZE + 32;

        uint j = jj * 64;
        uint is = jj * 2;
        uchar u1 = uchar(1u << (2 * jj));
        uchar u2 = uchar(2u << (2 * jj));
        device const uchar* ql = qs + j / 2;
        uchar2 sm1 = q5k_get_scale_min(is, scales);
        uchar2 sm2 = q5k_get_scale_min(is + 1, scales);
        float d1 = d * float(sm1.x);
        float m1 = dmin * float(sm1.y);
        float d2 = d * float(sm2.x);
        float m2 = dmin * float(sm2.y);
        uint y_base = b * QK_K + j;

        // Vectorized by 4: the scalar form is latency-bound on a dependent
        // per-element chain rather than bandwidth- or FLOP-bound. float4 /
        // uchar4 loads plus four independent partial accumulators break
        // that chain.
        float4 acc4 = float4(0.0);
        device const uchar4* ql4 = (device const uchar4*)ql;
        device const uchar4* qh4 = (device const uchar4*)qh;
        device const float4* xl4 = (device const float4*)(x_row + y_base);
        device const float4* xh4 = (device const float4*)(x_row + y_base + 32);
        for (uint l = 0; l < 8; l++) {
            uchar4 qlv = ql4[l];
            uchar4 qhv = qh4[l];
            float4 lo = float4(float(qlv.x & 0xF), float(qlv.y & 0xF),
                               float(qlv.z & 0xF), float(qlv.w & 0xF));
            float4 hi_lo = float4((qhv.x & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u1) != 0 ? 16.0 : 0.0);
            acc4 += xl4[l] * (d1 * (lo + hi_lo) - m1);

            float4 up = float4(float(qlv.x >> 4), float(qlv.y >> 4),
                               float(qlv.z >> 4), float(qlv.w >> 4));
            float4 hi_up = float4((qhv.x & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u2) != 0 ? 16.0 : 0.0);
            acc4 += xh4[l] * (d2 * (up + hi_up) - m2);
        }
        acc += acc4.x + acc4.y + acc4.z + acc4.w;
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        y[row_idx * n_total + n] = total;
    }
}

// Benchmarking aid, not used in inference: touches the same bytes as
// `gemm_batch_q5k_fused_simd`, in the same order and with the same dispatch
// shape, but only accumulates raw bytes instead of dequantizing. Timing it
// against the real kernel separates memory-bound from arithmetic-bound.
kernel void bandwidth_floor_q5k(device const uchar* w_q5k [[buffer(0)]],
                                device float* y [[buffer(1)]],
                                constant uint& k_dim [[buffer(2)]],
                                constant uint& n_total [[buffer(3)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint sgid [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    uint n = tgid.x * sgs_per_tg + sgid;
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q5k + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    uint chunks = nb * 4;

    uint acc = 0;
    for (uint c = lane; c < chunks; c += 32) {
        uint b = c / 4;
        uint jj = c % 4;
        device const uchar* block = row + b * BLOCK_Q5_K_SIZE;
        device const uchar* qh = block + 4 + K_SCALE_SIZE;
        device const uchar* ql = block + 4 + K_SCALE_SIZE + 32 + (jj * 64) / 2;
        device const uchar4* ql4 = (device const uchar4*)ql;
        device const uchar4* qh4 = (device const uchar4*)qh;
        for (uint l = 0; l < 8; l++) {
            uchar4 a = ql4[l];
            uchar4 b4 = qh4[l];
            acc += uint(a.x) + uint(a.y) + uint(a.z) + uint(a.w) + uint(b4.x) +
                   uint(b4.y) + uint(b4.z) + uint(b4.w);
        }
        acc += uint(block[0]) + uint(block[4]);
    }
    float total = simd_sum(float(acc));
    if (lane == 0) {
        y[n] = total;
    }
}

// Q, K and V in one dispatch. All three multiply the same `x`, so merging
// them pays only once for the per-dispatch fixed cost, which dominates for
// the smaller K and V projections.
//
// The row index space is concatenated: [0, n_q) is Q, [n_q, n_q+n_k) is K,
// then V. Outputs stay in three separate buffers because RoPE and the KV
// append address them separately downstream.
kernel void gemm_qkv_q5k_fused_simd(device const float* x [[buffer(0)]],
                                    device const uchar* w_q [[buffer(1)]],
                                    device const uchar* w_k [[buffer(2)]],
                                    device const uchar* w_v [[buffer(3)]],
                                    device float* y_q [[buffer(4)]],
                                    device float* y_k [[buffer(5)]],
                                    device float* y_v [[buffer(6)]],
                                    constant uint& k_dim [[buffer(7)]],
                                    constant uint& n_q [[buffer(8)]],
                                    constant uint& n_kv [[buffer(9)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint sgid [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    uint row = tgid.x * sgs_per_tg + sgid;
    uint total = n_q + 2 * n_kv;
    if (row >= total) {
        return;
    }
    device const uchar* w;
    device float* y;
    uint n;
    if (row < n_q) {
        w = w_q;
        y = y_q;
        n = row;
    } else if (row < n_q + n_kv) {
        w = w_k;
        y = y_k;
        n = row - n_q;
    } else {
        w = w_v;
        y = y_v;
        n = row - n_q - n_kv;
    }

    uint nb = k_dim / QK_K;
    device const uchar* wrow = w + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    uint chunks = nb * 4;

    float acc = 0.0;
    for (uint c = lane; c < chunks; c += 32) {
        uint b = c / 4;
        uint jj = c % 4;
        device const uchar* block = wrow + b * BLOCK_Q5_K_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        ushort dmin_bits = ushort(block[2]) | (ushort(block[3]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));
        device const uchar* scales = block + 4;
        device const uchar* qh = block + 4 + K_SCALE_SIZE;
        device const uchar* qs = block + 4 + K_SCALE_SIZE + 32;

        uint j = jj * 64;
        uint is = jj * 2;
        uchar u1 = uchar(1u << (2 * jj));
        uchar u2 = uchar(2u << (2 * jj));
        device const uchar* ql = qs + j / 2;
        uchar2 sm1 = q5k_get_scale_min(is, scales);
        uchar2 sm2 = q5k_get_scale_min(is + 1, scales);
        float d1 = d * float(sm1.x);
        float m1 = dmin * float(sm1.y);
        float d2 = d * float(sm2.x);
        float m2 = dmin * float(sm2.y);
        uint y_base = b * QK_K + j;

        float4 acc4 = float4(0.0);
        device const uchar4* ql4 = (device const uchar4*)ql;
        device const uchar4* qh4 = (device const uchar4*)qh;
        device const float4* xl4 = (device const float4*)(x + y_base);
        device const float4* xh4 = (device const float4*)(x + y_base + 32);
        for (uint l = 0; l < 8; l++) {
            uchar4 qlv = ql4[l];
            uchar4 qhv = qh4[l];
            float4 lo = float4(float(qlv.x & 0xF), float(qlv.y & 0xF),
                               float(qlv.z & 0xF), float(qlv.w & 0xF));
            float4 hi_lo = float4((qhv.x & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u1) != 0 ? 16.0 : 0.0);
            acc4 += xl4[l] * (d1 * (lo + hi_lo) - m1);

            float4 up = float4(float(qlv.x >> 4), float(qlv.y >> 4),
                               float(qlv.z >> 4), float(qlv.w >> 4));
            float4 hi_up = float4((qhv.x & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u2) != 0 ? 16.0 : 0.0);
            acc4 += xh4[l] * (d2 * (up + hi_up) - m2);
        }
        acc += acc4.x + acc4.y + acc4.z + acc4.w;
    }
    float total_dot = simd_sum(acc);
    if (lane == 0) {
        y[n] = total_dot;
    }
}

// Up to four expert weight matrices bound directly on one dispatch —
// Inkling's shared-expert projections, where every shared expert of a layer
// multiplies the same normed hidden state. Structured like
// `gemv_iq1s_grouped8` (grid `(row, slot)`, select among the bound weight
// buffers, `y[e * n_total + n]`), but SIMD-cooperative like
// `gemm_batch_q5k_fused_simd`: one simdgroup per `(row, slot)` pair,
// 64-element chunks dealt round-robin to lanes so the weight reads stay
// coalesced, and a `simd_sum` reduction.
//
// `x_stride` says how far apart the slots' input rows are: 0 for gate and
// up, where every slot reads the same hidden state, and `k_dim` for a
// down projection reading its own row out of a flat `[count, k_dim]`
// `SwiGLU` buffer. One parameter instead of two kernels, because the same
// format serves both roles across Inkling's two shared-expert triples.
//
// Four slots, not two, because a slot is a *virtual* expert: the two shared
// experts' gate and up matrices share this one format within a layer, so the
// caller packs `[gate_e0, gate_e1, up_e0, up_e1]` into a single dispatch and
// doubles its physical row count (4096 -> 8192 on the `Q5_K` layers). K3
// measured this GEMV family's throughput tracking rows per dispatch across a
// 10x range, and row width within one dispatch is the mechanism that
// survived — concurrent encoders, which would have let two narrow dispatches
// overlap instead, measured zero.
//
// Four and not eight: each binding is a full weight matrix the driver must
// make resident, and 2 shared experts x 2 projections is what the model has.
// `count` bounds the slots actually read, so a down projection still runs at
// `count == 2` with the spare slots bound to a duplicate.
kernel void gemv_q5k_grouped4_simd(device const float* x [[buffer(0)]],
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
    device const uchar* w_q5k = e == 0 ? w0 : (e == 1 ? w1 : (e == 2 ? w2 : w3));
    device const float* x_row = x + (ulong)e * x_stride;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_q5k + (ulong)n * (ulong)nb * BLOCK_Q5_K_SIZE;
    uint chunks = nb * 4;

    float acc = 0.0;
    for (uint c = lane; c < chunks; c += 32) {
        uint b = c / 4;
        uint jj = c % 4;
        device const uchar* block = row + b * BLOCK_Q5_K_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        ushort dmin_bits = ushort(block[2]) | (ushort(block[3]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));
        device const uchar* scales = block + 4;
        device const uchar* qh = block + 4 + K_SCALE_SIZE;
        device const uchar* qs = block + 4 + K_SCALE_SIZE + 32;

        uint j = jj * 64;
        uint is = jj * 2;
        uchar u1 = uchar(1u << (2 * jj));
        uchar u2 = uchar(2u << (2 * jj));
        device const uchar* ql = qs + j / 2;
        uchar2 sm1 = q5k_get_scale_min(is, scales);
        uchar2 sm2 = q5k_get_scale_min(is + 1, scales);
        float d1 = d * float(sm1.x);
        float m1 = dmin * float(sm1.y);
        float d2 = d * float(sm2.x);
        float m2 = dmin * float(sm2.y);
        uint y_base = b * QK_K + j;

        float4 acc4 = float4(0.0);
        device const uchar4* ql4 = (device const uchar4*)ql;
        device const uchar4* qh4 = (device const uchar4*)qh;
        device const float4* xl4 = (device const float4*)(x_row + y_base);
        device const float4* xh4 = (device const float4*)(x_row + y_base + 32);
        for (uint l = 0; l < 8; l++) {
            uchar4 qlv = ql4[l];
            uchar4 qhv = qh4[l];
            float4 lo = float4(float(qlv.x & 0xF), float(qlv.y & 0xF),
                               float(qlv.z & 0xF), float(qlv.w & 0xF));
            float4 hi_lo = float4((qhv.x & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u1) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u1) != 0 ? 16.0 : 0.0);
            acc4 += xl4[l] * (d1 * (lo + hi_lo) - m1);

            float4 up = float4(float(qlv.x >> 4), float(qlv.y >> 4),
                               float(qlv.z >> 4), float(qlv.w >> 4));
            float4 hi_up = float4((qhv.x & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.y & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.z & u2) != 0 ? 16.0 : 0.0,
                                  (qhv.w & u2) != 0 ? 16.0 : 0.0);
            acc4 += xh4[l] * (d2 * (up + hi_up) - m2);
        }
        acc += acc4.x + acc4.y + acc4.z + acc4.w;
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        y[e * n_total + n] = total;
    }
}

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_q5_K_f32_impl`, rewritten against our buffer ABI (x, w, y,
// k_dim, n_total; row-major weights with a `nb * BLOCK_Q5_K_SIZE` row stride;
// a single column of x).
//
// Structural differences from `gemm_batch_q5k_fused_simd` above, which is
// what this replaced on the `rows == 1` decode paths:
//
//  1. Loop order is inverted. That kernel puts the row loop outside and
//     re-reads `x` from device memory for every row; this stages 32
//     activations into registers (`yl`/`yh`) once per 256-element super-block
//     and reuses them across `nr0` output rows, so x traffic drops by `nr0`.
//  2. The `dmin` term is factored out of the element loop. That kernel
//     evaluates `d1 * (q + hi) - m1` per element; here `sum(y) * dmin * m` is
//     folded into one multiply per sub-block via `sumy`.
//  3. The high nibble's `>> 4` is folded into a single `/16` on the
//     accumulator instead of a shift per element (`q & 0xF0` accumulates 16x
//     too large, divided once at the end).
//  4. Lane mapping is 4 super-blocks x 8 intra-block positions
//     (`ix = tiisg % 4`, `tid = tiisg / 4`) instead of dealing `nb * 4`
//     64-element chunks round-robin across all 32 lanes. A consequence that
//     matters more than it looks: that kernel re-reads the block's whole
//     32-byte `qh` in each of its 4 chunks, 128 bytes per block where 32
//     exist; here each lane reads its own 8.
//  5. Scales are decoded with the ggml `kmask1/2/3` uint16 trick (4 masked
//     16-bit ops for 8 six-bit values) rather than our per-`j`
//     `q5k_get_scale_min`.
//
// `gemm_batch_q5k_fused_simd` vectorizes (float4/uchar4) where this is
// scalar-but-unrolled; that is the one axis where ours was ahead, and it did
// not make up the difference. Measured by
// `diagnostic_gemv_bandwidth_ours_vs_llamacpp`: 40.3 -> 157.0 GB/s on a 92MB
// working set, against a 184.3 GB/s byte-touching floor.
//
// ONE super-block of ONE weight row, dotted against activations already
// staged in registers. Shared by the plain and merged-QKV entry points below
// so the dequant arithmetic — the part with a correctness story — exists once.
inline float q5k_lcpp_block_dot(device const uchar* blk,
                                thread const float* yl,
                                thread const float* yh,
                                float4 sumy,
                                short q_offset,
                                short l0,
                                short iq,
                                uchar hm1,
                                uchar hm2,
                                uchar hm3,
                                uchar hm4) {
    device const uchar* q1 = blk + 4 + K_SCALE_SIZE + 32 + q_offset;
    device const uchar* q2 = q1 + 64;
    device const uchar* qh = blk + 4 + K_SCALE_SIZE + l0;
    device const half* dh = (device const half*)blk;
    device const ushort* a = (device const ushort*)(blk + 4) + iq;

    const ushort kmask1 = 0x3f3f;
    const ushort kmask2 = 0x0f0f;
    const ushort kmask3 = 0xc0c0;
    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;
    sc16[0] = a[0] & kmask1;
    sc16[1] = a[2] & kmask1;
    sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
    sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

    float4 acc1 = float4(0.0);
    float4 acc2 = float4(0.0);
    for (short l = 0; l < 8; ++l) {
        uchar h = qh[l];
        acc1[0] += yl[l + 0] * float(q1[l] & 0x0F);
        acc1[1] += yl[l + 8] * float(q1[l] & 0xF0);
        acc1[2] += yh[l + 0] * float(q2[l] & 0x0F);
        acc1[3] += yh[l + 8] * float(q2[l] & 0xF0);
        acc2[0] += (h & hm1) != 0 ? yl[l + 0] : 0.0;
        acc2[1] += (h & hm2) != 0 ? yl[l + 8] : 0.0;
        acc2[2] += (h & hm3) != 0 ? yh[l + 0] : 0.0;
        acc2[3] += (h & hm4) != 0 ? yh[l + 8] : 0.0;
    }

    return float(dh[0]) * (float(sc8[0]) * (acc1[0] + 16.0 * acc2[0]) +
                           float(sc8[1]) * (acc1[1] / 16.0 + 16.0 * acc2[1]) +
                           float(sc8[4]) * (acc1[2] + 16.0 * acc2[2]) +
                           float(sc8[5]) * (acc1[3] / 16.0 + 16.0 * acc2[3])) -
           float(dh[1]) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                           sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
}

// The lane's slice of one super-block of activations, plus the four partial
// sums the `dmin` term needs. Uniform across every weight row a simdgroup
// touches, which is exactly why staging it pays.
#define Q5K_LCPP_STAGE_Y(y1)                        \
    device const float* y2 = (y1) + 128;            \
    float4 sumy = float4(0.0);                      \
    for (short l = 0; l < 8; ++l) {                 \
        yl[l + 0] = (y1)[l + 0];                    \
        sumy[0] += yl[l + 0];                       \
        yl[l + 8] = (y1)[l + 32];                   \
        sumy[1] += yl[l + 8];                       \
        yh[l + 0] = y2[l + 0];                      \
        sumy[2] += yh[l + 0];                       \
        yh[l + 8] = y2[l + 32];                     \
        sumy[3] += yh[l + 8];                       \
    }

// The lane -> (super-block, intra-block position) split, shared by both entry
// points. `ix` picks one of 4 super-blocks, `tid` one of 8 positions within
// it; together they cover a super-block's 128 `qs` bytes exactly once.
#define Q5K_LCPP_LANE_SETUP(tiisg)                  \
    const short tid = (tiisg) / 4;                  \
    const short ix = (tiisg) % 4;                   \
    const short iq = tid / 4;                       \
    const short ir = tid % 4;                       \
    const short l0 = 8 * ir;                        \
    const short q_offset = 32 * iq + l0;            \
    const short y_offset = 64 * iq + l0;            \
    const uchar hm1 = uchar(1u << (2 * iq));        \
    const uchar hm2 = uchar(hm1 << 1);              \
    const uchar hm3 = uchar(hm1 << 4);              \
    const uchar hm4 = uchar(hm2 << 4)

// `mr` is the number of INPUT rows (llama.cpp's `r1ptg`) one threadgroup
// carries; `row_tile` says which group of `mr` it is, and `rows` bounds the
// tail. `mr == 1` reproduces the single-row kernel exactly — same staging,
// same `q5k_lcpp_block_dot`, same accumulation order — so the multi-row
// entry points are not a second implementation of the dequant arithmetic and
// cannot drift from it.
//
// Loop order is input-row-outer, output-row-inner. The alternative (stage all
// `mr` rows once, then walk the weight rows) would hold `mr * 36` floats of
// staged activations and spill past `mr == 2`; this holds one row's 36 and
// re-reads the super-block's weight bytes `mr` times instead. Those re-reads
// are back-to-back over a `nr0 * 176`-byte window that is already in cache,
// where the activations would have cost registers on every iteration.
//
// The consequence for the caller is that each `(output row, input row)` pair
// is computed by exactly the same sequence of operations as the `rows == 1`
// kernel would, bit for bit.
template <ushort nr0, ushort mr>
void gemv_q5k_llamacpp_impl(device const float* x,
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
    const uint nb01 = nb * BLOCK_Q5_K_SIZE;  // row stride in bytes
    const uint first_row = (tgpig.x * nsg + sgitg) * nr0;
    const uint first_m = row_tile * mr;
    if (first_row >= n_total || first_m >= rows) {
        return;
    }
    float sumf[nr0 * mr];
    for (ushort r = 0; r < nr0 * mr; ++r) {
        sumf[r] = 0.0;
    }

    float yl[16], yh[16];
    Q5K_LCPP_LANE_SETUP(tiisg);

    // Both tails are handled by CLAMPING the row index, not by breaking out
    // of the loop. `sumf` is indexed by both loop counters, so it only lives
    // in registers if both loops unroll, and a data-dependent `break` stops
    // that. Clamping keeps every read in bounds — a wasted lane recomputes a
    // valid row — and the stores below drop the results that do not belong to
    // a real row. This is llama.cpp's own approach in `kernel_mul_mv_ext_*`,
    // where an out-of-range row reads `src0`/`src1` from offset zero and is
    // discarded at store time. Measured against the `break` form it was a
    // wash on this GPU (within the diagnostic's noise band at every shape);
    // it is kept because the tail behaviour is then independent of what the
    // compiler decided to unroll.
    for (uint i = ix; i < nb; i += 4) {
        for (ushort m = 0; m < mr; ++m) {
            const uint mm = min(first_m + m, rows - 1);
            device const float* y1 =
                x + (ulong)mm * (ulong)k_dim + i * QK_K + y_offset;
            Q5K_LCPP_STAGE_Y(y1);

            for (ushort row = 0; row < nr0; ++row) {
                const uint rr = min(first_row + row, n_total - 1);
                device const uchar* blk =
                    w + (ulong)rr * (ulong)nb01 + (ulong)i * BLOCK_Q5_K_SIZE;
                sumf[row * mr + m] += q5k_lcpp_block_dot(
                    blk, yl, yh, sumy, q_offset, l0, iq, hm1, hm2, hm3, hm4);
            }
        }
    }

    // `if`, not `break`, for the same unrolling reason as the loop above.
    // Uniform across the simdgroup either way, so `simd_sum` is safe.
    for (ushort row = 0; row < nr0; ++row) {
        for (ushort m = 0; m < mr; ++m) {
            float tot = simd_sum(sumf[row * mr + m]);
            if (tiisg == 0 && first_row + row < n_total && first_m + m < rows) {
                y[(ulong)(first_m + m) * (ulong)n_total + first_row + row] = tot;
            }
        }
    }
}

#define GEMV_Q5K_LLAMACPP_ENTRY(NAME, NR0)                                          \
    kernel void NAME(device const float* x [[buffer(0)]],                           \
                     device const uchar* w [[buffer(1)]],                           \
                     device float* y [[buffer(2)]],                                 \
                     constant uint& k_dim [[buffer(3)]],                            \
                     constant uint& n_total [[buffer(4)]],                          \
                     uint3 tgpig [[threadgroup_position_in_grid]],                  \
                     ushort tiisg [[thread_index_in_simdgroup]],                    \
                     ushort sgitg [[simdgroup_index_in_threadgroup]],               \
                     ushort nsg [[simdgroups_per_threadgroup]]) {                   \
        gemv_q5k_llamacpp_impl<NR0, 1>(x, w, y, k_dim, n_total, 1, 0, tgpig,        \
                                       tiisg, sgitg, nsg);                          \
    }

// Multi-row entry points: `x` is `[rows, k_dim]` and `y` is `[rows, n_total]`
// flat, the same layout `gemm_batch_q5k_fused` takes, plus one binding —
// `rows` at buffer(5), which the single-row ABI had no need of because its
// grid's `y` extent WAS the row count. Here the grid's `y` extent is the
// number of `mr`-row tiles, so the tail has to be passed.
#define GEMV_Q5K_LLAMACPP_MR_ENTRY(NAME, NR0, MR)                                   \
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
        gemv_q5k_llamacpp_impl<NR0, MR>(x, w, y, k_dim, n_total, rows, tgpig.y,     \
                                        tgpig, tiisg, sgitg, nsg);                  \
    }

// `nr0 = 1` is llama.cpp's own `N_R0_Q5_K`. 2 and 4 are ours: Inkwell's
// decode shapes are much narrower than the ones llama.cpp tuned against, and
// the register-reuse payoff scales with `nr0` until the register file spills.
// `_r4` is what production routes to; `_r1`/`_r2` stay for the diagnostic,
// which is what showed the payoff (106.7 / 147.2 / 157.0 GB/s at 92MB).
GEMV_Q5K_LLAMACPP_ENTRY(gemv_q5k_llamacpp_r1, 1)
GEMV_Q5K_LLAMACPP_ENTRY(gemv_q5k_llamacpp_r2, 2)
GEMV_Q5K_LLAMACPP_ENTRY(gemv_q5k_llamacpp_r4, 4)

// Small-batch variants, llama.cpp's `kernel_mul_mv_ext_q5_K_f32_r1_{2..5}`
// role: the range where a prefill or speculative-verify forward is too narrow
// for a tiled GEMM but far too wide for `gemm_batch_q5k_fused`'s one serial
// thread per output row.
//
// All five exist so `diagnostic_gemv_multirow_bandwidth` can time the tile
// against its alternatives; which one production routes to per `rows` is
// `MetalBackend::lcpp_multirow_tile`, and on this GPU that is `mr2` at two
// rows and `mr1` above. `mr1` is not a degenerate case — it puts the batch on
// the grid's row axis, so one dispatch does what `rows` separate single-row
// dispatches would, with every input row resident at once.
GEMV_Q5K_LLAMACPP_MR_ENTRY(gemv_q5k_llamacpp_mr1, 4, 1)
GEMV_Q5K_LLAMACPP_MR_ENTRY(gemv_q5k_llamacpp_mr2, 4, 2)
GEMV_Q5K_LLAMACPP_MR_ENTRY(gemv_q5k_llamacpp_mr3, 4, 3)
GEMV_Q5K_LLAMACPP_MR_ENTRY(gemv_q5k_llamacpp_mr4, 4, 4)
GEMV_Q5K_LLAMACPP_MR_ENTRY(gemv_q5k_llamacpp_mr5, 4, 5)

// Merged Q/K/V counterpart of `gemv_q5k_llamacpp_r4`, replacing
// `gemm_qkv_q5k_fused_simd` on the `rows == 1` decode path. Same ABI as that
// kernel: one concatenated row space `[0, n_q)` = Q, `[n_q, n_q + n_kv)` = K,
// then V, with three separate output buffers because `RoPE` and the KV append
// address them separately downstream.
//
// Merging matters more here than it did for the old kernel, not less. The
// staged `yl`/`yh`/`sumy` are a function of `x` alone, and Q, K and V all
// multiply the SAME `x` — so one staging pass now serves up to 4 rows drawn
// from any of the three weights, where three separate dispatches would repeat
// it three times. That the simdgroup's 4 rows may straddle a Q/K or K/V
// boundary is why the weight pointer is recomputed per row from `first_row +
// row` instead of bumped by `nb01`; the arithmetic is per-row and free next
// to the memory traffic it replaces.
kernel void gemv_qkv_q5k_llamacpp_r4(device const float* x [[buffer(0)]],
                                     device const uchar* w_q [[buffer(1)]],
                                     device const uchar* w_k [[buffer(2)]],
                                     device const uchar* w_v [[buffer(3)]],
                                     device float* y_q [[buffer(4)]],
                                     device float* y_k [[buffer(5)]],
                                     device float* y_v [[buffer(6)]],
                                     constant uint& k_dim [[buffer(7)]],
                                     constant uint& n_q [[buffer(8)]],
                                     constant uint& n_kv [[buffer(9)]],
                                     uint3 tgpig [[threadgroup_position_in_grid]],
                                     ushort tiisg [[thread_index_in_simdgroup]],
                                     ushort sgitg [[simdgroup_index_in_threadgroup]],
                                     ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint nb = k_dim / QK_K;
    const uint nb01 = nb * BLOCK_Q5_K_SIZE;
    const uint total = n_q + 2 * n_kv;
    const uint first_row = (tgpig.x * nsg + sgitg) * 4;
    if (first_row >= total) {
        return;
    }

    float sumf[4] = {0.0, 0.0, 0.0, 0.0};
    float yl[16], yh[16];
    Q5K_LCPP_LANE_SETUP(tiisg);

    device const float* y1 = x + ix * QK_K + y_offset;

    for (uint i = ix; i < nb; i += 4) {
        Q5K_LCPP_STAGE_Y(y1);

        for (ushort row = 0; row < 4; ++row) {
            uint gr = first_row + row;
            if (gr >= total) {
                break;
            }
            device const uchar* w = gr < n_q ? w_q : (gr < n_q + n_kv ? w_k : w_v);
            uint local = gr < n_q ? gr : (gr < n_q + n_kv ? gr - n_q : gr - n_q - n_kv);
            device const uchar* blk =
                w + (ulong)local * (ulong)nb01 + (ulong)i * BLOCK_Q5_K_SIZE;
            sumf[row] += q5k_lcpp_block_dot(blk, yl, yh, sumy, q_offset, l0, iq,
                                            hm1, hm2, hm3, hm4);
        }

        y1 += 4 * QK_K;
    }

    for (ushort row = 0; row < 4; ++row) {
        uint gr = first_row + row;
        if (gr >= total) {
            break;
        }
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            if (gr < n_q) {
                y_q[gr] = tot;
            } else if (gr < n_q + n_kv) {
                y_k[gr - n_q] = tot;
            } else {
                y_v[gr - n_q - n_kv] = tot;
            }
        }
    }
}

// Grouped counterpart of `gemv_q5k_llamacpp_r4`, replacing
// `gemv_q5k_grouped4_simd` on the shared-expert path. Our grouped-4 ABI
// unchanged: four weight slots, `count` bounding the live ones, `x_stride`
// choosing between "every slot reads the same hidden state" (gate/up, 0) and
// "each slot reads its own row" (down, `k_dim`), output at
// `y[e * n_total + n]`.
//
// The body is `gemv_q5k_llamacpp_impl` verbatim — the slot only shifts the
// input and output base pointers, so the dequant arithmetic and the tail
// guard are not duplicated and cannot drift.
//
// Note what this does NOT do: a simdgroup belongs to exactly one slot, so the
// staged activations are shared across that simdgroup's 4 output rows but not
// across slots. Sharing them across slots would need the slots concatenated
// into one row space (as `gemv_qkv_q5k_llamacpp_r4` does for Q/K/V), which is
// only sound when `x_stride == 0`; the down projection would break. Whether
// the 4-slot packing is worth its grid shape at all is a dispatch-side
// question, measured by `diagnostic_shared_expert_grouped_packing`.
kernel void gemv_q5k_llamacpp_grouped4(device const float* x [[buffer(0)]],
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
    gemv_q5k_llamacpp_impl<4, 1>(x + (ulong)e * (ulong)x_stride, w,
                                 y + (ulong)e * (ulong)n_total, k_dim, n_total, 1,
                                 0, tgpig, tiisg, sgitg, nsg);
}
