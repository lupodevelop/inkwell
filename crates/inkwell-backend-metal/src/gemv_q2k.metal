// Fused Q2_K dequant + GEMV: the weight row is dequantized on the fly from
// its packed bytes while the dot product accumulates, so no f32 intermediate
// is materialized and the upload stays quantized (~0.33 bytes/weight rather
// than 4). Bit layout ported field-for-field from
// `inkwell_gguf::dequant::dequantize_q2_k`, itself ported from GGML's
// `dequantize_row_q2_K`.
//
// Super-block layout: 16 bytes of packed (scale, min) nibble pairs, 64
// bytes of 2-bit quants, then `d` and `dmin` as 2 bytes of fp16 each.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define BLOCK_Q2_K_SIZE 84u

// One thread per output row `n`. `w_q2k` is the tensor's raw Q2_K bytes,
// row `n` starting at `w_q2k + n * (k_dim / QK_K) * BLOCK_Q2_K_SIZE` — the
// same row-major convention as `gemv_f32`, just packed. `k_dim` must be a
// multiple of `QK_K`.
kernel void gemv_q2k_fused(device const float* x [[buffer(0)]],
                            device const uchar* w_q2k [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_q2k + (ulong)n * (ulong)nb * BLOCK_Q2_K_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q2_K_SIZE;
        device const uchar* scales = block;
        device const uchar* qs = block + 16;

        ushort d_bits = ushort(block[80]) | (ushort(block[81]) << 8);
        ushort dmin_bits = ushort(block[82]) | (ushort(block[83]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));

        uint is = 0;
        for (uint half_idx = 0; half_idx < 2; half_idx++) {
            device const uchar* q = qs + half_idx * 32;
            uint shift = 0;
            for (uint j = 0; j < 4; j++) {
                uchar sc0 = scales[is]; is++;
                float dl0 = d * float(sc0 & 0xF);
                float ml0 = dmin * float(sc0 >> 4);
                for (uint l = 0; l < 16; l++) {
                    uint v = (uint(q[l]) >> shift) & 3u;
                    acc += x[k] * (dl0 * float(v) - ml0);
                    k++;
                }

                uchar sc1 = scales[is]; is++;
                float dl1 = d * float(sc1 & 0xF);
                float ml1 = dmin * float(sc1 >> 4);
                for (uint l = 0; l < 16; l++) {
                    uint v = (uint(q[16 + l]) >> shift) & 3u;
                    acc += x[k] * (dl1 * float(v) - ml1);
                    k++;
                }

                shift += 2;
            }
        }
    }
    y[n] = acc;
}

// Batched form: `x` is `[rows, k_dim]`, `y` is `[rows, n_total]`, one
// dispatch for the whole batch, as in `gemm_batch_f32`.
kernel void gemm_batch_q2k_fused(device const float* x [[buffer(0)]],
                                   device const uchar* w_q2k [[buffer(1)]],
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
    device const uchar* row = w_q2k + (ulong)n * (ulong)nb * BLOCK_Q2_K_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_Q2_K_SIZE;
        device const uchar* scales = block;
        device const uchar* qs = block + 16;

        ushort d_bits = ushort(block[80]) | (ushort(block[81]) << 8);
        ushort dmin_bits = ushort(block[82]) | (ushort(block[83]) << 8);
        float d = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));

        uint is = 0;
        for (uint half_idx = 0; half_idx < 2; half_idx++) {
            device const uchar* q = qs + half_idx * 32;
            uint shift = 0;
            for (uint j = 0; j < 4; j++) {
                uchar sc0 = scales[is]; is++;
                float dl0 = d * float(sc0 & 0xF);
                float ml0 = dmin * float(sc0 >> 4);
                for (uint l = 0; l < 16; l++) {
                    uint v = (uint(q[l]) >> shift) & 3u;
                    acc += x_row[k] * (dl0 * float(v) - ml0);
                    k++;
                }

                uchar sc1 = scales[is]; is++;
                float dl1 = d * float(sc1 & 0xF);
                float ml1 = dmin * float(sc1 >> 4);
                for (uint l = 0; l < 16; l++) {
                    uint v = (uint(q[16 + l]) >> shift) & 3u;
                    acc += x_row[k] * (dl1 * float(v) - ml1);
                    k++;
                }

                shift += 2;
            }
        }
    }
    y[row_idx * n_total + n] = acc;
}
