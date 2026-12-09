// Fused IQ2_XXS dequant + GEMV: the weight row is dequantized on the fly
// from its packed bytes while the dot product accumulates, with no separate
// dequant pass. Ported field-for-field from
// `inkwell_gguf::dequant::dequantize_iq2_xxs`, itself ported from GGML's
// `dequantize_row_iq2_xxs`.
//
// Block layout (66 bytes per 256-weight superblock): 2 bytes of f16 scale
// `d`, then 64 bytes of `qs` as 8 groups of 8 bytes, one per 32-element
// sub-block. Within a group, bytes 0..3 are codebook indices into the fixed
// 256-point `iq2xxs_grid` (8 weights each), and bytes 4..7 form a u32 whose
// top 4 bits give the sub-block scale factor and whose low 28 bits hold four
// 7-bit indices into the `ksigns_iq2xs` sign table (one per codebook entry).
// Both lookup tables are copied byte-for-byte from GGML.
#include <metal_stdlib>
using namespace metal;

#define QK_K 256u
#define BLOCK_IQ2_XXS_SIZE 66u
// Analogous to llama.cpp's `N_R0`, which amortizes per-threadgroup LUT
// staging over several rows. Kept at 1 here: larger values trade away more
// occupancy than the staging saves for these shapes.
#define ROWS_PER_SIMDGROUP 4u

constant uchar ksigns_iq2xs[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

constant ulong iq2xxs_grid[256] = {
    0x0808080808080808UL, 0x080808080808082bUL, 0x0808080808081919UL, 0x0808080808082b08UL,
    0x0808080808082b2bUL, 0x0808080808190819UL, 0x0808080808191908UL, 0x08080808082b0808UL,
    0x08080808082b082bUL, 0x08080808082b2b08UL, 0x08080808082b2b2bUL, 0x0808080819080819UL,
    0x0808080819081908UL, 0x0808080819190808UL, 0x0808080819192b08UL, 0x08080808192b0819UL,
    0x08080808192b1908UL, 0x080808082b080808UL, 0x080808082b08082bUL, 0x080808082b082b2bUL,
    0x080808082b2b082bUL, 0x0808081908080819UL, 0x0808081908081908UL, 0x0808081908190808UL,
    0x0808081908191919UL, 0x0808081919080808UL, 0x080808192b081908UL, 0x080808192b192b08UL,
    0x0808082b08080808UL, 0x0808082b0808082bUL, 0x0808082b082b082bUL, 0x0808082b2b08082bUL,
    0x0808190808080819UL, 0x0808190808081908UL, 0x0808190808190808UL, 0x08081908082b0819UL,
    0x08081908082b1908UL, 0x0808190819080808UL, 0x080819081908082bUL, 0x0808190819082b08UL,
    0x08081908192b0808UL, 0x080819082b080819UL, 0x080819082b081908UL, 0x080819082b190808UL,
    0x080819082b2b1908UL, 0x0808191908080808UL, 0x080819190808082bUL, 0x0808191908082b08UL,
    0x08081919082b0808UL, 0x080819191908192bUL, 0x08081919192b2b19UL, 0x080819192b080808UL,
    0x080819192b190819UL, 0x0808192b08082b19UL, 0x0808192b08190808UL, 0x0808192b19080808UL,
    0x0808192b2b081908UL, 0x0808192b2b2b1908UL, 0x08082b0808080808UL, 0x08082b0808081919UL,
    0x08082b0808082b08UL, 0x08082b0808191908UL, 0x08082b08082b2b08UL, 0x08082b0819080819UL,
    0x08082b0819081908UL, 0x08082b0819190808UL, 0x08082b081919082bUL, 0x08082b082b082b08UL,
    0x08082b1908081908UL, 0x08082b1919080808UL, 0x08082b2b0808082bUL, 0x08082b2b08191908UL,
    0x0819080808080819UL, 0x0819080808081908UL, 0x0819080808190808UL, 0x08190808082b0819UL,
    0x0819080819080808UL, 0x08190808192b0808UL, 0x081908082b081908UL, 0x081908082b190808UL,
    0x081908082b191919UL, 0x0819081908080808UL, 0x0819081908082b08UL, 0x08190819082b0808UL,
    0x0819081919190808UL, 0x0819081919192b2bUL, 0x081908192b080808UL, 0x0819082b082b1908UL,
    0x0819082b19081919UL, 0x0819190808080808UL, 0x0819190808082b08UL, 0x08191908082b0808UL,
    0x08191908082b1919UL, 0x0819190819082b19UL, 0x081919082b080808UL, 0x0819191908192b08UL,
    0x08191919192b082bUL, 0x0819192b08080808UL, 0x0819192b0819192bUL, 0x08192b0808080819UL,
    0x08192b0808081908UL, 0x08192b0808190808UL, 0x08192b0819080808UL, 0x08192b082b080819UL,
    0x08192b1908080808UL, 0x08192b1908081919UL, 0x08192b192b2b0808UL, 0x08192b2b19190819UL,
    0x082b080808080808UL, 0x082b08080808082bUL, 0x082b080808082b2bUL, 0x082b080819081908UL,
    0x082b0808192b0819UL, 0x082b08082b080808UL, 0x082b08082b08082bUL, 0x082b0819082b2b19UL,
    0x082b081919082b08UL, 0x082b082b08080808UL, 0x082b082b0808082bUL, 0x082b190808080819UL,
    0x082b190808081908UL, 0x082b190808190808UL, 0x082b190819080808UL, 0x082b19081919192bUL,
    0x082b191908080808UL, 0x082b191919080819UL, 0x082b1919192b1908UL, 0x082b192b2b190808UL,
    0x082b2b0808082b08UL, 0x082b2b08082b0808UL, 0x082b2b082b191908UL, 0x082b2b2b19081908UL,
    0x1908080808080819UL, 0x1908080808081908UL, 0x1908080808190808UL, 0x1908080808192b08UL,
    0x19080808082b0819UL, 0x19080808082b1908UL, 0x1908080819080808UL, 0x1908080819082b08UL,
    0x190808081919192bUL, 0x19080808192b0808UL, 0x190808082b080819UL, 0x190808082b081908UL,
    0x190808082b190808UL, 0x1908081908080808UL, 0x19080819082b0808UL, 0x19080819192b0819UL,
    0x190808192b080808UL, 0x190808192b081919UL, 0x1908082b08080819UL, 0x1908082b08190808UL,
    0x1908082b19082b08UL, 0x1908082b1919192bUL, 0x1908082b192b2b08UL, 0x1908190808080808UL,
    0x1908190808082b08UL, 0x19081908082b0808UL, 0x190819082b080808UL, 0x190819082b192b19UL,
    0x190819190819082bUL, 0x19081919082b1908UL, 0x1908192b08080808UL, 0x19082b0808080819UL,
    0x19082b0808081908UL, 0x19082b0808190808UL, 0x19082b0819080808UL, 0x19082b0819081919UL,
    0x19082b1908080808UL, 0x19082b1919192b08UL, 0x19082b19192b0819UL, 0x19082b192b08082bUL,
    0x19082b2b19081919UL, 0x19082b2b2b190808UL, 0x1919080808080808UL, 0x1919080808082b08UL,
    0x1919080808190819UL, 0x1919080808192b19UL, 0x19190808082b0808UL, 0x191908082b080808UL,
    0x191908082b082b08UL, 0x1919081908081908UL, 0x191908191908082bUL, 0x191908192b2b1908UL,
    0x1919082b2b190819UL, 0x191919082b190808UL, 0x191919082b19082bUL, 0x1919191908082b2bUL,
    0x1919192b08080819UL, 0x1919192b19191908UL, 0x19192b0808080808UL, 0x19192b0808190819UL,
    0x19192b0808192b19UL, 0x19192b08192b1908UL, 0x19192b1919080808UL, 0x19192b2b08082b08UL,
    0x192b080808081908UL, 0x192b080808190808UL, 0x192b080819080808UL, 0x192b0808192b2b08UL,
    0x192b081908080808UL, 0x192b081919191919UL, 0x192b082b08192b08UL, 0x192b082b192b0808UL,
    0x192b190808080808UL, 0x192b190808081919UL, 0x192b191908190808UL, 0x192b19190819082bUL,
    0x192b19192b081908UL, 0x192b2b081908082bUL, 0x2b08080808080808UL, 0x2b0808080808082bUL,
    0x2b08080808082b2bUL, 0x2b08080819080819UL, 0x2b0808082b08082bUL, 0x2b08081908081908UL,
    0x2b08081908192b08UL, 0x2b08081919080808UL, 0x2b08082b08190819UL, 0x2b08190808080819UL,
    0x2b08190808081908UL, 0x2b08190808190808UL, 0x2b08190808191919UL, 0x2b08190819080808UL,
    0x2b081908192b0808UL, 0x2b08191908080808UL, 0x2b0819191908192bUL, 0x2b0819192b191908UL,
    0x2b08192b08082b19UL, 0x2b08192b19080808UL, 0x2b08192b192b0808UL, 0x2b082b080808082bUL,
    0x2b082b1908081908UL, 0x2b082b2b08190819UL, 0x2b19080808081908UL, 0x2b19080808190808UL,
    0x2b190808082b1908UL, 0x2b19080819080808UL, 0x2b1908082b2b0819UL, 0x2b1908190819192bUL,
    0x2b1908192b080808UL, 0x2b19082b19081919UL, 0x2b19190808080808UL, 0x2b191908082b082bUL,
    0x2b19190819081908UL, 0x2b19191919190819UL, 0x2b192b082b080819UL, 0x2b192b19082b0808UL,
    0x2b2b08080808082bUL, 0x2b2b080819190808UL, 0x2b2b08082b081919UL, 0x2b2b081908082b19UL,
    0x2b2b082b08080808UL, 0x2b2b190808192b08UL, 0x2b2b2b0819190808UL, 0x2b2b2b1908081908UL,
};

constant uchar kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// One thread per output row `n`. `w_iq2xxs` is the tensor's raw IQ2_XXS
// bytes, row `n` starting at `w_iq2xxs + n * (k_dim / QK_K) * BLOCK_IQ2_XXS_SIZE`
// — same row-major convention as `gemv_q2k_fused`. `k_dim` must be a
// multiple of `QK_K`.
kernel void gemv_iq2xxs_fused(device const float* x [[buffer(0)]],
                               device const uchar* w_iq2xxs [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant uint& k_dim [[buffer(3)]],
                               constant uint& n_total [[buffer(4)]],
                               uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq2xxs + (ulong)n * (ulong)nb * BLOCK_IQ2_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ2_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            device const uchar* chunk = qs + ib32 * 8;
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
            for (uint l = 0; l < 4; l++) {
                ulong grid = iq2xxs_grid[chunk[l]];
                uchar signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                for (uint j = 0; j < 8; j++) {
                    float gv = float((grid >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[n] = acc;
}

// Group-bind dispatch: up to 8 expert weight buffers are bound at fixed
// slots (buffers 1..8) and one dispatch computes all of them, instead of one
// dispatch per expert. The `gid.y` axis selects which bound buffer via a
// ternary chain, since Metal has no dynamic array of `device` pointers
// outside argument buffers.
//
// Buffers beyond `count` are unused but must still be bound to something
// valid, because Metal validates every bound buffer even when no thread
// reads it. The caller repeats the last real weight buffer into the unused
// slots rather than binding null.
kernel void gemv_iq2xxs_grouped8(device const float* x [[buffer(0)]],
                                  device const uchar* w0 [[buffer(1)]],
                                  device const uchar* w1 [[buffer(2)]],
                                  device const uchar* w2 [[buffer(3)]],
                                  device const uchar* w3 [[buffer(4)]],
                                  device const uchar* w4 [[buffer(5)]],
                                  device const uchar* w5 [[buffer(6)]],
                                  device const uchar* w6 [[buffer(7)]],
                                  device const uchar* w7 [[buffer(8)]],
                                  device float* y [[buffer(9)]],
                                  constant uint& k_dim [[buffer(10)]],
                                  constant uint& n_total [[buffer(11)]],
                                  constant uint& count [[buffer(12)]],
                                  uint2 gid [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg_dims [[threads_per_threadgroup]]) {
    // Codebook and sign tables are staged into threadgroup memory (2176 of
    // the 32KB budget) and read from there in the inner loop: every lookup
    // is divergent, and divergent indexing into `constant` space serializes
    // on Apple GPUs instead of broadcasting. llama.cpp's
    // `kernel_mul_mv_iq2_xxs_f32` stages the same two tables (`svalues` /
    // `ssigns`) for the same reason.
    threadgroup ulong grid_s[256];
    threadgroup uchar signs_s[128];
    uint tg_size = tg_dims.x * tg_dims.y;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq2xxs_grid[i];
    }
    for (uint i = tid; i < 128; i += tg_size) {
        signs_s[i] = ksigns_iq2xs[i];
    }
    // Every thread must reach this barrier, so the bounds check goes below
    // it, never above.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = gid.x;
    uint e = gid.y;
    if (n >= n_total || e >= count) {
        return;
    }
    device const uchar* w_iq2xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq2xxs + (ulong)n * (ulong)nb * BLOCK_IQ2_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ2_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            device const uchar* chunk = qs + ib32 * 8;
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
            for (uint l = 0; l < 4; l++) {
                ulong grid = grid_s[chunk[l]];
                uchar signs = signs_s[(aux1 >> (7 * l)) & 127];
                for (uint j = 0; j < 8; j++) {
                    float gv = float((grid >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[e * n_total + n] = acc;
}

// Like `gemv_iq2xxs_grouped8`, but for N different inputs against N
// different weight matrices rather than one input broadcast to N weights.
// That is the MoE down-projection's shape: each routed expert's down-weight
// multiplies that expert's own SwiGLU output. Buffers 0..7 hold the inputs,
// 8..15 the weights; both are selected by the `gid.y` expert axis.
kernel void gemv_iq2xxs_grouped8_multix(device const float* x0 [[buffer(0)]],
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
    // Codebook and sign tables staged into threadgroup memory: divergent
    // indexing into `constant` space serializes on Apple GPUs. llama.cpp
    // stages the same tables for the same reason.
    threadgroup ulong grid_s[256];
    threadgroup uchar signs_s[128];
    uint tg_size = tg_dims.x * tg_dims.y;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq2xxs_grid[i];
    }
    for (uint i = tid; i < 128; i += tg_size) {
        signs_s[i] = ksigns_iq2xs[i];
    }
    // Every thread must reach this barrier, so bounds checks go below it.
    threadgroup_barrier(mem_flags::mem_threadgroup);


    uint n = gid.x;
    uint e = gid.y;
    if (n >= n_total || e >= count) {
        return;
    }
    device const uchar* w_iq2xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;
    device const float* x =
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq2xxs + (ulong)n * (ulong)nb * BLOCK_IQ2_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ2_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            device const uchar* chunk = qs + ib32 * 8;
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
            for (uint l = 0; l < 4; l++) {
                ulong grid = grid_s[chunk[l]];
                uchar signs = signs_s[(aux1 >> (7 * l)) & 127];
                for (uint j = 0; j < 8; j++) {
                    float gv = float((grid >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[e * n_total + n] = acc;
}

// Batched form: `x` is `[rows, k_dim]`, `y` is `[rows, n_total]` — same
// grouping as `gemm_batch_q2k_fused`.
kernel void gemm_batch_iq2xxs_fused(device const float* x [[buffer(0)]],
                                     device const uchar* w_iq2xxs [[buffer(1)]],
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
    device const uchar* row = w_iq2xxs + (ulong)n * (ulong)nb * BLOCK_IQ2_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ2_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            device const uchar* chunk = qs + ib32 * 8;
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
            for (uint l = 0; l < 4; l++) {
                ulong grid = iq2xxs_grid[chunk[l]];
                uchar signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                for (uint j = 0; j < 8; j++) {
                    float gv = float((grid >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x_row[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[row_idx * n_total + n] = acc;
}

// SIMD-cooperative variant of `gemv_iq2xxs_grouped8`. Giving one thread a
// whole output row leaves adjacent threads reading weight rows far apart,
// the classic uncoalesced-GEMV shape. Here one simdgroup (32 lanes)
// cooperates on one row: the row's `nb * 8` 32-element sub-blocks are dealt
// round-robin to the lanes, so lanes read consecutive 8-byte `qs` chunks and
// consecutive 32-float slices of `x`, and partial dot products are reduced
// with `simd_sum`. Structure follows llama.cpp's
// `kernel_mul_mv_iq2_xxs_f32` (rows per simdgroup plus `simd_sum`).
kernel void gemv_iq2xxs_grouped8_simd(device const float* x [[buffer(0)]],
                                      device const uchar* w0 [[buffer(1)]],
                                      device const uchar* w1 [[buffer(2)]],
                                      device const uchar* w2 [[buffer(3)]],
                                      device const uchar* w3 [[buffer(4)]],
                                      device const uchar* w4 [[buffer(5)]],
                                      device const uchar* w5 [[buffer(6)]],
                                      device const uchar* w6 [[buffer(7)]],
                                      device const uchar* w7 [[buffer(8)]],
                                      device float* y [[buffer(9)]],
                                      constant uint& k_dim [[buffer(10)]],
                                      constant uint& n_total [[buffer(11)]],
                                      constant uint& count [[buffer(12)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint sgid [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup ulong grid_s[256];
    threadgroup uchar signs_s[128];
    uint tid = sgid * 32 + lane;
    uint tg_size = sgs_per_tg * 32;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq2xxs_grid[i];
    }
    for (uint i = tid; i < 128; i += tg_size) {
        signs_s[i] = ksigns_iq2xs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup handles ROWS_PER_SIMDGROUP consecutive rows, so the
    // fixed per-threadgroup cost (LUT staging plus a barrier) is amortized
    // over more work. llama.cpp's `N_R0_IQ2_XXS` serves the same purpose.
    uint row0 = (tgid.x * sgs_per_tg + sgid) * ROWS_PER_SIMDGROUP;
    uint e = tgid.y;
    if (row0 >= n_total || e >= count) {
        return;
    }
    device const uchar* w_iq2xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;

    uint nb = k_dim / QK_K;
    uint row_bytes = nb * BLOCK_IQ2_XXS_SIZE;
    uint sub_blocks = nb * (QK_K / 32);

    for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {
        uint n = row0 + r;
        if (n >= n_total) {
            break;
        }
        device const uchar* row = w_iq2xxs + (ulong)n * (ulong)row_bytes;
        float acc = 0.0;
        for (uint s = lane; s < sub_blocks; s += 32) {
            uint b = s / (QK_K / 32);
            uint ib32 = s % (QK_K / 32);
            device const uchar* block = row + b * BLOCK_IQ2_XXS_SIZE;
            ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
            float d = float(as_type<half>(d_bits));
            device const uchar* chunk = block + 2 + ib32 * 8;
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
            uint k = s * 32;
            for (uint l = 0; l < 4; l++) {
                ulong grid = grid_s[chunk[l]];
                uchar signs = signs_s[(aux1 >> (7 * l)) & 127];
                for (uint j = 0; j < 8; j++) {
                    float gv = float((grid >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
        float total = simd_sum(acc);
        if (lane == 0) {
            y[e * n_total + n] = total;
        }
    }
}


// Benchmarking aid, not used in inference: reads the same bytes as
// `gemv_iq2xxs_grouped8_simd` but does no dequant arithmetic, so the two can
// be compared to tell memory-bound from arithmetic-bound.
kernel void bandwidth_floor_iq2xxs(device const uchar* w0 [[buffer(0)]],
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
    device const uchar* row = w0 + (ulong)n * (ulong)nb * BLOCK_IQ2_XXS_SIZE;
    uint sub_blocks = nb * (QK_K / 32);
    uint acc = 0;
    for (uint s = lane; s < sub_blocks; s += 32) {
        uint b = s / (QK_K / 32);
        uint ib32 = s % (QK_K / 32);
        device const uchar* chunk = row + b * BLOCK_IQ2_XXS_SIZE + 2 + ib32 * 8;
        for (uint t = 0; t < 8; t++) {
            acc += uint(chunk[t]);
        }
    }
    float total = simd_sum(float(acc));
    if (lane == 0) {
        y[n] = total;
    }
}

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_iq2_xxs_f32_impl`, rewritten against our grouped-8 ABI (same
// buffer slots and `y[e * n_total + n]` layout as
// `gemv_iq2xxs_grouped8_simd`, so the two can be benchmarked at an identical
// dispatch shape).
//
// The decode arithmetic and the two lookup tables are ours, unchanged. What
// is ported is the loop STRUCTURE, the same three changes as the `IQ1_S` port
// in `gemv_iq1s.metal`:
//
//  1. Loop order inverted. `gemv_iq2xxs_grouped8_simd` puts the row loop
//     outside the sub-block loop and re-reads `x` from device memory for
//     every element of every row — 32 dependent device loads per 32-element
//     sub-block per row. Here the sub-block loop is outside: 32 activations
//     stage into registers (`yl`) once and serve all `ROWS_PER_SIMDGROUP`
//     rows, so x traffic falls by 4 and the load latency leaves the
//     accumulation chain.
//  2. The scale is applied once per (sub-block, row) rather than folded into
//     every element's multiply.
//  3. A per-row accumulator, so advancing to the next weight row is a pointer
//     bump instead of a fresh outer pass over the whole row.
//
// The lane -> sub-block mapping (`ix = tiisg`, stride 32) is the same in both,
// as is the threadgroup-staged LUT.
//
// `LUT_IN_THREADGROUP` selects where the 2KB codebook and 128-byte sign table
// are read from: staged into threadgroup memory (llama.cpp's choice, and
// ours) or addressed directly in `constant` space. Two entry points because
// the answer is a measurement, not a principle — see
// `diagnostic_iq2xxs_lut_placement`.
//
// `SIGNS_POPCOUNT` drops the sign table altogether. `ksigns_iq2xs[i]` is
// exactly `i | (popcount(i) & 1) << 7` (verifiable entry by entry against the
// table above: the low 7 bits are the index, the top bit is its parity), so
// the 7-bit index already IS the low seven sign bits and only the eighth has
// to be computed. That turns one dependent byte gather per codebook entry
// into one `popcount`, and removes the `kmask_iq2xs` gather in the element
// loop with it (`kmask_iq2xs[j] == 1 << j`). Since these kernels measure
// gather-bound rather than bandwidth-bound, removing a gather is the
// hypothesis worth testing.
#define GEMV_IQ2XXS_LLAMACPP_BODY(LUT_IN_THREADGROUP, SIGNS_POPCOUNT)             \
    threadgroup ulong grid_s[LUT_IN_THREADGROUP ? 256 : 1];                       \
    threadgroup uchar signs_s[(LUT_IN_THREADGROUP && !SIGNS_POPCOUNT) ? 128 : 1]; \
    if (LUT_IN_THREADGROUP) {                                                     \
        uint tid = sgid * 32 + lane;                                              \
        uint tg_size = sgs_per_tg * 32;                                           \
        for (uint i = tid; i < 256; i += tg_size) {                               \
            grid_s[i] = iq2xxs_grid[i];                                           \
        }                                                                         \
        if (!SIGNS_POPCOUNT) {                                                    \
            for (uint i = tid; i < 128; i += tg_size) {                           \
                signs_s[i] = ksigns_iq2xs[i];                                     \
            }                                                                     \
        }                                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    }                                                                             \
                                                                                  \
    uint row0 = (tgid.x * sgs_per_tg + sgid) * ROWS_PER_SIMDGROUP;                \
    uint e = tgid.y;                                                              \
    if (row0 >= n_total || e >= count) {                                          \
        return;                                                                   \
    }                                                                             \
    device const uchar* w_iq2xxs =                                                \
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :                   \
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;                             \
                                                                                  \
    uint nb = k_dim / QK_K;                                                       \
    uint row_bytes = nb * BLOCK_IQ2_XXS_SIZE;                                     \
    uint sub_blocks = nb * (QK_K / 32);                                           \
                                                                                  \
    float yl[32];                                                                 \
    float sumf[ROWS_PER_SIMDGROUP];                                               \
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {                               \
        sumf[r] = 0.0;                                                            \
    }                                                                             \
                                                                                  \
    for (uint s = lane; s < sub_blocks; s += 32) {                                \
        device const float* y4 = x + s * 32;                                      \
        for (uint i = 0; i < 32; i++) {                                           \
            yl[i] = y4[i];                                                        \
        }                                                                         \
                                                                                  \
        uint b = s / (QK_K / 32);                                                 \
        uint ib32 = s % (QK_K / 32);                                              \
        device const uchar* blk = w_iq2xxs + (ulong)row0 * (ulong)row_bytes +     \
                                  (ulong)b * BLOCK_IQ2_XXS_SIZE;                  \
                                                                                  \
        for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {                           \
            /* Tail guard: `n_total` need not divide the tiling. */               \
            if (row0 + r >= n_total) {                                            \
                break;                                                            \
            }                                                                     \
            ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);               \
            float d = float(as_type<half>(d_bits));                               \
            device const uchar* chunk = blk + 2 + ib32 * 8;                       \
            uint aux1 = uint(chunk[4]) | (uint(chunk[5]) << 8) |                  \
                        (uint(chunk[6]) << 16) | (uint(chunk[7]) << 24);          \
            float db = d * (0.5 + float(aux1 >> 28)) * 0.25;                      \
                                                                                  \
            float sum = 0.0;                                                      \
            for (uint l = 0; l < 4; l++) {                                        \
                ulong grid = LUT_IN_THREADGROUP ? grid_s[chunk[l]]                \
                                                : iq2xxs_grid[chunk[l]];          \
                uint si = (aux1 >> (7 * l)) & 127;                                \
                uint signs = SIGNS_POPCOUNT                                       \
                    ? (si | ((uint(popcount(si)) & 1u) << 7))                     \
                    : uint(LUT_IN_THREADGROUP ? signs_s[si] : ksigns_iq2xs[si]);  \
                for (uint j = 0; j < 8; j++) {                                    \
                    float gv = float((grid >> (8 * j)) & 0xFFu);                  \
                    bool neg = SIGNS_POPCOUNT                                     \
                        ? ((signs >> j) & 1u) != 0                                \
                        : (signs & uint(kmask_iq2xs[j])) != 0;                    \
                    float sign = neg ? -1.0 : 1.0;                                \
                    sum += yl[8 * l + j] * gv * sign;                             \
                }                                                                 \
            }                                                                     \
            sumf[r] += db * sum;                                                  \
                                                                                  \
            blk += row_bytes;                                                     \
        }                                                                         \
    }                                                                             \
                                                                                  \
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {                               \
        if (row0 + r >= n_total) {                                                \
            break;                                                                \
        }                                                                         \
        float total = simd_sum(sumf[r]);                                          \
        if (lane == 0) {                                                          \
            y[e * n_total + row0 + r] = total;                                    \
        }                                                                         \
    }

#define GEMV_IQ2XXS_LLAMACPP_ENTRY(NAME, LUT_IN_THREADGROUP, SIGNS_POPCOUNT)        \
    kernel void NAME(device const float* x [[buffer(0)]],                           \
                     device const uchar* w0 [[buffer(1)]],                          \
                     device const uchar* w1 [[buffer(2)]],                          \
                     device const uchar* w2 [[buffer(3)]],                          \
                     device const uchar* w3 [[buffer(4)]],                          \
                     device const uchar* w4 [[buffer(5)]],                          \
                     device const uchar* w5 [[buffer(6)]],                          \
                     device const uchar* w6 [[buffer(7)]],                          \
                     device const uchar* w7 [[buffer(8)]],                          \
                     device float* y [[buffer(9)]],                                 \
                     constant uint& k_dim [[buffer(10)]],                           \
                     constant uint& n_total [[buffer(11)]],                         \
                     constant uint& count [[buffer(12)]],                           \
                     uint3 tgid [[threadgroup_position_in_grid]],                   \
                     uint sgid [[simdgroup_index_in_threadgroup]],                  \
                     uint lane [[thread_index_in_simdgroup]],                       \
                     uint sgs_per_tg [[simdgroups_per_threadgroup]]) {              \
        GEMV_IQ2XXS_LLAMACPP_BODY(LUT_IN_THREADGROUP, SIGNS_POPCOUNT)               \
    }

GEMV_IQ2XXS_LLAMACPP_ENTRY(gemv_iq2xxs_llamacpp_grouped8, true, false)
GEMV_IQ2XXS_LLAMACPP_ENTRY(gemv_iq2xxs_llamacpp_grouped8_const, false, false)
// Staged codebook, computed signs: the one gather the staged variant still
// does per codebook entry, removed. MEASURED AND NOT ROUTED — 56.8 GB/s
// against 55.7 for the table version at the real routed shape (6 experts,
// 2048 rows, k 4096), a 2% edge that does not clear this repo's 10% gate for
// changing a wired kernel. Kept as the recorded answer to "is the sign table
// what bounds IQ2_XXS": it is not, so the remaining 3.3x to the 184 GB/s
// floor is elsewhere.
GEMV_IQ2XXS_LLAMACPP_ENTRY(gemv_iq2xxs_llamacpp_grouped8_popcnt, true, true)
