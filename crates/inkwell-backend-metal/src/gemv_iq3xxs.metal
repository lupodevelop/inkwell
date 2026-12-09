// Fused IQ3_XXS dequant + GEMV. Ported field-for-field from
// `inkwell_gguf::dequant::dequantize_iq3_xxs`, itself ported from
// llama.cpp/GGML's `dequantize_row_iq3_xxs` / `iq3xxs_grid`.
//
// The sign tables `ksigns_iq2xs` / `kmask_iq2xs` are shared with
// gemv_iq2xxs.metal: both files are concatenated into a single
// compilation unit by inkwell-backend-metal's lib.rs. Only the codebook
// differs — `iq3xxs_grid` entries are u32 (4 packed bytes) rather than u64.

#define BLOCK_IQ3_XXS_SIZE 98u

constant uint iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// One thread per output row `n`. `w_iq3xxs` row layout: 2 bytes `d` (fp16)
// + 64 bytes `qs` (grid-index pairs) + 32 bytes `scales_and_signs`, same
// row-major convention as `gemv_iq2xxs_fused`.
kernel void gemv_iq3xxs_fused(device const float* x [[buffer(0)]],
                               device const uchar* w_iq3xxs [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant uint& k_dim [[buffer(3)]],
                               constant uint& n_total [[buffer(4)]],
                               uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq3xxs + (ulong)n * (ulong)nb * BLOCK_IQ3_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ3_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;
        device const uchar* scales_and_signs = block + 2 + 64;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint aux32 = uint(scales_and_signs[ib32 * 4]) |
                         (uint(scales_and_signs[ib32 * 4 + 1]) << 8) |
                         (uint(scales_and_signs[ib32 * 4 + 2]) << 16) |
                         (uint(scales_and_signs[ib32 * 4 + 3]) << 24);
            float db = d * (0.5 + float(aux32 >> 28)) * 0.5;
            for (uint l = 0; l < 4; l++) {
                uchar idx1 = qs[ib32 * 8 + 2 * l];
                uchar idx2 = qs[ib32 * 8 + 2 * l + 1];
                uchar signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                uint grid1 = iq3xxs_grid[idx1];
                uint grid2 = iq3xxs_grid[idx2];
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid1 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid2 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j + 4]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[n] = acc;
}

// Same "N different inputs against N different weight buffers, one
// dispatch" shape as `gemv_iq2xxs_grouped8_multix` in gemv_iq2xxs.metal:
// what the MoE down-projection needs, since each routed expert has its own
// SwiGLU output. IQ3_XXS has no shared-single-input counterpart because
// nothing in this engine needs one.
kernel void gemv_iq3xxs_grouped8_multix(device const float* x0 [[buffer(0)]],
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
    threadgroup uint grid_s[256];
    threadgroup uchar signs_s[128];
    uint tg_size = tg_dims.x * tg_dims.y;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq3xxs_grid[i];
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
    device const uchar* w_iq3xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;
    device const float* x =
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq3xxs + (ulong)n * (ulong)nb * BLOCK_IQ3_XXS_SIZE;

    float acc = 0.0;
    uint k = 0;
    for (uint b = 0; b < nb; b++) {
        device const uchar* block = row + b * BLOCK_IQ3_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;
        device const uchar* scales_and_signs = block + 2 + 64;

        for (uint ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint aux32 = uint(scales_and_signs[ib32 * 4]) |
                         (uint(scales_and_signs[ib32 * 4 + 1]) << 8) |
                         (uint(scales_and_signs[ib32 * 4 + 2]) << 16) |
                         (uint(scales_and_signs[ib32 * 4 + 3]) << 24);
            float db = d * (0.5 + float(aux32 >> 28)) * 0.5;
            for (uint l = 0; l < 4; l++) {
                uchar idx1 = qs[ib32 * 8 + 2 * l];
                uchar idx2 = qs[ib32 * 8 + 2 * l + 1];
                uchar signs = signs_s[(aux32 >> (7 * l)) & 127];
                uint grid1 = grid_s[idx1];
                uint grid2 = grid_s[idx2];
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid1 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid2 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j + 4]) != 0 ? -1.0 : 1.0;
                    acc += x[k] * (db * gv * sign);
                    k++;
                }
            }
        }
    }
    y[e * n_total + n] = acc;
}

// SIMD-cooperative variant of `gemv_iq3xxs_grouped8_multix`, structured
// like `gemv_iq2xxs_grouped8_simd`: one simdgroup per output row, sub-blocks
// dealt round-robin to lanes so weight and `x` reads stay coalesced, and
// partials reduced with `simd_sum`.
kernel void gemv_iq3xxs_grouped8_multix_simd(device const float* x0 [[buffer(0)]],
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
                                             uint3 tgid [[threadgroup_position_in_grid]],
                                             uint sgid [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup uint grid_s[256];
    threadgroup uchar signs_s[128];
    uint tid = sgid * 32 + lane;
    uint tg_size = sgs_per_tg * 32;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq3xxs_grid[i];
    }
    for (uint i = tid; i < 128; i += tg_size) {
        signs_s[i] = ksigns_iq2xs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = tgid.x * sgs_per_tg + sgid;
    uint e = tgid.y;
    if (n >= n_total || e >= count) {
        return;
    }
    device const float* x =
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;
    device const uchar* w_iq3xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;

    uint nb = k_dim / QK_K;
    device const uchar* row = w_iq3xxs + (ulong)n * (ulong)nb * BLOCK_IQ3_XXS_SIZE;
    uint sub_blocks = nb * (QK_K / 32);

    float acc = 0.0;
    for (uint s = lane; s < sub_blocks; s += 32) {
        uint b = s / (QK_K / 32);
        uint ib32 = s % (QK_K / 32);
        device const uchar* block = row + b * BLOCK_IQ3_XXS_SIZE;
        ushort d_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const uchar* qs = block + 2;
        device const uchar* scales_and_signs = block + 2 + 64;
        uint aux32 = uint(scales_and_signs[ib32 * 4]) |
                     (uint(scales_and_signs[ib32 * 4 + 1]) << 8) |
                     (uint(scales_and_signs[ib32 * 4 + 2]) << 16) |
                     (uint(scales_and_signs[ib32 * 4 + 3]) << 24);
        float db = d * (0.5 + float(aux32 >> 28)) * 0.5;
        uint k = s * 32;
        for (uint l = 0; l < 4; l++) {
            uchar idx1 = qs[ib32 * 8 + 2 * l];
            uchar idx2 = qs[ib32 * 8 + 2 * l + 1];
            uchar signs = signs_s[(aux32 >> (7 * l)) & 127];
            uint grid1 = grid_s[idx1];
            uint grid2 = grid_s[idx2];
            for (uint j = 0; j < 4; j++) {
                float gv = float((grid1 >> (8 * j)) & 0xFFu);
                float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                acc += x[k] * (db * gv * sign);
                k++;
            }
            for (uint j = 0; j < 4; j++) {
                float gv = float((grid2 >> (8 * j)) & 0xFFu);
                float sign = (signs & kmask_iq2xs[j + 4]) != 0 ? -1.0 : 1.0;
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

// ---------------------------------------------------------------------------
// Adapted from llama.cpp (MIT), `ggml/src/ggml-metal/ggml-metal.metal`,
// `kernel_mul_mv_iq3_xxs_f32_impl`, rewritten against our grouped-8 `multix`
// ABI (eight `x` buffers and eight weight buffers, one per routed expert;
// same buffer slots and `y[e * n_total + n]` layout as
// `gemv_iq3xxs_grouped8_multix_simd`, so the two can be benchmarked at an
// identical dispatch shape).
//
// The decode arithmetic and both lookup tables are ours, unchanged. What is
// ported is the loop structure, the same three changes as the `IQ2_XXS` port:
// the sub-block loop moves outside the row loop so 32 activations stage into
// registers once and serve all `ROWS_PER_SIMDGROUP` rows; the scale applies
// once per (sub-block, row); and advancing to the next weight row is a
// pointer bump instead of a fresh outer pass.
//
// Unlike the kernel it replaces, this one gives each simdgroup
// `ROWS_PER_SIMDGROUP` output rows rather than one, so its dispatch grid is
// `n.div_ceil(simdgroups * ROWS_PER_SIMDGROUP)` and NOT
// `n.div_ceil(simdgroups)`. Getting that wrong computes a quarter of the rows
// and reports four times the throughput.
kernel void gemv_iq3xxs_llamacpp_grouped8_multix(device const float* x0 [[buffer(0)]],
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
                                                 uint3 tgid [[threadgroup_position_in_grid]],
                                                 uint sgid [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup uint grid_s[256];
    threadgroup uchar signs_s[128];
    uint tid = sgid * 32 + lane;
    uint tg_size = sgs_per_tg * 32;
    for (uint i = tid; i < 256; i += tg_size) {
        grid_s[i] = iq3xxs_grid[i];
    }
    for (uint i = tid; i < 128; i += tg_size) {
        signs_s[i] = ksigns_iq2xs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * sgs_per_tg + sgid) * ROWS_PER_SIMDGROUP;
    uint e = tgid.y;
    if (row0 >= n_total || e >= count) {
        return;
    }
    device const float* x =
        e == 0 ? x0 : e == 1 ? x1 : e == 2 ? x2 : e == 3 ? x3 :
        e == 4 ? x4 : e == 5 ? x5 : e == 6 ? x6 : x7;
    device const uchar* w_iq3xxs =
        e == 0 ? w0 : e == 1 ? w1 : e == 2 ? w2 : e == 3 ? w3 :
        e == 4 ? w4 : e == 5 ? w5 : e == 6 ? w6 : w7;

    uint nb = k_dim / QK_K;
    uint row_bytes = nb * BLOCK_IQ3_XXS_SIZE;
    uint sub_blocks = nb * (QK_K / 32);

    float yl[32];
    float sumf[ROWS_PER_SIMDGROUP];
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {
        sumf[r] = 0.0;
    }

    for (uint s = lane; s < sub_blocks; s += 32) {
        device const float* y4 = x + s * 32;
        for (uint i = 0; i < 32; i++) {
            yl[i] = y4[i];
        }

        uint b = s / (QK_K / 32);
        uint ib32 = s % (QK_K / 32);
        device const uchar* blk =
            w_iq3xxs + (ulong)row0 * (ulong)row_bytes + (ulong)b * BLOCK_IQ3_XXS_SIZE;

        for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {
            // Tail guard: `n_total` need not divide the tiling.
            if (row0 + r >= n_total) {
                break;
            }
            ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
            float d = float(as_type<half>(d_bits));
            device const uchar* qs = blk + 2;
            device const uchar* scales_and_signs = blk + 2 + 64;
            uint aux32 = uint(scales_and_signs[ib32 * 4]) |
                         (uint(scales_and_signs[ib32 * 4 + 1]) << 8) |
                         (uint(scales_and_signs[ib32 * 4 + 2]) << 16) |
                         (uint(scales_and_signs[ib32 * 4 + 3]) << 24);
            float db = d * (0.5 + float(aux32 >> 28)) * 0.5;

            float sum = 0.0;
            for (uint l = 0; l < 4; l++) {
                uchar idx1 = qs[ib32 * 8 + 2 * l];
                uchar idx2 = qs[ib32 * 8 + 2 * l + 1];
                uchar signs = signs_s[(aux32 >> (7 * l)) & 127];
                uint grid1 = grid_s[idx1];
                uint grid2 = grid_s[idx2];
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid1 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j]) != 0 ? -1.0 : 1.0;
                    sum += yl[8 * l + j] * gv * sign;
                }
                for (uint j = 0; j < 4; j++) {
                    float gv = float((grid2 >> (8 * j)) & 0xFFu);
                    float sign = (signs & kmask_iq2xs[j + 4]) != 0 ? -1.0 : 1.0;
                    sum += yl[8 * l + 4 + j] * gv * sign;
                }
            }
            sumf[r] += db * sum;

            blk += row_bytes;
        }
    }

    for (uint r = 0; r < ROWS_PER_SIMDGROUP; r++) {
        if (row0 + r >= n_total) {
            break;
        }
        float total = simd_sum(sumf[r]);
        if (lane == 0) {
            y[e * n_total + row0 + r] = total;
        }
    }
}
