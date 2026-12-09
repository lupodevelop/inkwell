// Fused Q3_K dequant + GEMV/GEMM, same structure as gemv_q2k.metal. Bit
// layout ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q3_k`, itself ported from GGML's
// `dequantize_row_q3_K`, including the kmask1/kmask2 6-bit scale-unpacking
// bit-twiddle, which is not derivable from the GGUF spec alone.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define BLOCK_Q3_K_SIZE 110u
#define KMASK1 0x03030303u
#define KMASK2 0x0f0f0f0fu

inline float q3k_row_dot(device const float* x,
                          device const uchar* row,
                          uint k_dim) {
    uint nb = k_dim / QK_K;
    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q3_K_SIZE;
        device const uchar* hmask = block;
        device const uchar* qs = block + 32;
        device const uchar* scales_raw = block + 96;

        ushort d_bits = ushort(block[108]) | (ushort(block[109]) << 8);
        float d_all = float(as_type<half>(d_bits));

        uint aux0 = uint(scales_raw[0]) | (uint(scales_raw[1]) << 8) |
                    (uint(scales_raw[2]) << 16) | (uint(scales_raw[3]) << 24);
        uint aux1 = uint(scales_raw[4]) | (uint(scales_raw[5]) << 8) |
                    (uint(scales_raw[6]) << 16) | (uint(scales_raw[7]) << 24);
        uint aux2 = uint(scales_raw[8]) | (uint(scales_raw[9]) << 8) |
                    (uint(scales_raw[10]) << 16) | (uint(scales_raw[11]) << 24);
        uint tmp = aux2;
        uint a2 = ((aux0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        uint a3 = ((aux1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        uint a0 = (aux0 & KMASK2) | ((tmp & KMASK1) << 4);
        uint a1 = (aux1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

        char scale_bytes[16] = {
            char(a0 & 0xFFu), char((a0 >> 8) & 0xFFu), char((a0 >> 16) & 0xFFu), char((a0 >> 24) & 0xFFu),
            char(a1 & 0xFFu), char((a1 >> 8) & 0xFFu), char((a1 >> 16) & 0xFFu), char((a1 >> 24) & 0xFFu),
            char(a2 & 0xFFu), char((a2 >> 8) & 0xFFu), char((a2 >> 16) & 0xFFu), char((a2 >> 24) & 0xFFu),
            char(a3 & 0xFFu), char((a3 >> 8) & 0xFFu), char((a3 >> 16) & 0xFFu), char((a3 >> 24) & 0xFFu),
        };

        uint is = 0;
        uchar m = 1;
        for (uint half_idx = 0; half_idx < 2; half_idx++) {
            device const uchar* q = qs + half_idx * 32;
            uint shift = 0;
            for (uint j = 0; j < 4; j++) {
                float dl0 = d_all * float(int(scale_bytes[is]) - 32);
                is++;
                for (uint l = 0; l < 16; l++) {
                    int low = int((q[l] >> shift) & 3);
                    int bias = ((hmask[l] & m) == 0) ? 4 : 0;
                    acc += x[k] * (dl0 * float(low - bias));
                    k++;
                }

                float dl1 = d_all * float(int(scale_bytes[is]) - 32);
                is++;
                for (uint l = 0; l < 16; l++) {
                    int low = int((q[l + 16] >> shift) & 3);
                    int bias = ((hmask[l + 16] & m) == 0) ? 4 : 0;
                    acc += x[k] * (dl1 * float(low - bias));
                    k++;
                }

                shift += 2;
                m <<= 1;
            }
        }
    }
    return acc;
}

kernel void gemv_q3k_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q3k [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q3k + (ulong)n * (ulong)nb * BLOCK_Q3_K_SIZE;
    y[n] = q3k_row_dot(x, row, k_dim);
}

kernel void gemm_batch_q3k_fused(device const float* x [[buffer(0)]],
                                   device const uchar* w_q3k [[buffer(1)]],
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
    device const uchar* row = w_q3k + (ulong)n * (ulong)nb * BLOCK_Q3_K_SIZE;
    y[row_idx * n_total + n] = q3k_row_dot(x_row, row, k_dim);
}
