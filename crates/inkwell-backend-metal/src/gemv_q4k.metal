// Fused Q4_K dequant + GEMV/GEMM, same structure as the other K-quant
// kernels. Bit layout ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q4_k`, itself ported from GGML's
// `dequantize_row_q4_K`.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define K_SCALE_SIZE 12u
#define BLOCK_Q4_K_SIZE 144u  // 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)

// Unpacks sub-block `j`'s 6-bit (scale, min) pair from the 12-byte `scales`
// array whose packing Q4_K and Q5_K share (GGML's `get_scale_min_k4`).
// Returned as (x=scale, y=min).
inline uchar2 q4k_get_scale_min(uint j, device const uchar* q) {
    if (j < 4) {
        return uchar2(q[j] & 63, q[j + 4] & 63);
    }
    return uchar2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                   (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

inline float q4k_row_dot(device const float* x,
                          device const uchar* row,
                          uint k_dim) {
    uint nb = k_dim / QK_K;
    float acc = 0.0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q4_K_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        ushort dmin_bits = ushort(block[2]) | (ushort(block[3]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));
        device const uchar* scales = block + 4;
        device const uchar* qs = block + 4 + K_SCALE_SIZE;
        uint base = b * QK_K;

        uint is = 0;
        for (uint j = 0; j < QK_K; j += 64) {
            device const uchar* q = qs + j / 2; // 32 bytes, two 4-bit halves
            uchar2 sm1 = q4k_get_scale_min(is, scales);
            uchar2 sm2 = q4k_get_scale_min(is + 1, scales);
            float d1 = d * float(sm1.x);
            float m1 = dmin * float(sm1.y);
            float d2 = d * float(sm2.x);
            float m2 = dmin * float(sm2.y);
            uint y_base = base + j;

            for (uint l = 0; l < 32; l++) {
                acc += x[y_base + l] * (d1 * float(q[l] & 0xF) - m1);
            }
            for (uint l = 0; l < 32; l++) {
                acc += x[y_base + 32 + l] * (d2 * float(q[l] >> 4) - m2);
            }
            is += 2;
        }
    }
    return acc;
}

kernel void gemv_q4k_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q4k [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q4k + (ulong)n * (ulong)nb * BLOCK_Q4_K_SIZE;
    y[n] = q4k_row_dot(x, row, k_dim);
}

kernel void gemm_batch_q4k_fused(device const float* x [[buffer(0)]],
                                   device const uchar* w_q4k [[buffer(1)]],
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
    device const uchar* row = w_q4k + (ulong)n * (ulong)nb * BLOCK_Q4_K_SIZE;
    y[row_idx * n_total + n] = q4k_row_dot(x_row, row, k_dim);
}
