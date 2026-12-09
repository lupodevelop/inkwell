// Fused causal self-attention (GQA-aware) over a still-quantized int8 KV
// cache: one thread per (query row, head), flash-attention-style online
// softmax so only a head_dim-sized accumulator is live rather than the
// whole score row. `k_i8`/`v_i8` are the cache's raw int8 bytes,
// dequantized inline (`float(v) * scale`). GQA head selection is
// `kv_h = h / (num_heads / num_kv_heads)`; the causal mask admits columns
// `0..=start_pos+row`.
//
// `acc`'s fixed size (256) is the upper bound on `head_dim`; the Rust
// caller checks it before dispatch, since Metal cannot fail a dispatch
// mid-flight.
//
// `window`: 0 means unbounded (plain causal), matching
// `inkwell_core::causal_self_attention_with_cache`'s `Option<usize>`. When
// nonzero, row `row` (absolute position `start_pos+row`) only admits
// columns `causal_limit+1-window ..= causal_limit` (clamped at 0), the same
// rule as the CPU reference.
kernel void causal_self_attention_int8kv_fused(
    device const float* q [[buffer(0)]],
    device const char* k_i8 [[buffer(1)]],
    device const float* k_scales [[buffer(2)]],
    device const char* v_i8 [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint& q_len [[buffer(6)]],
    constant uint& kv_len [[buffer(7)]],
    constant uint& start_pos [[buffer(8)]],
    constant uint& num_heads [[buffer(9)]],
    constant uint& num_kv_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    constant uint& window [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint h = gid.y;
    if (row >= q_len || h >= num_heads) {
        return;
    }

    uint group_size = num_heads / num_kv_heads;
    uint kv_h = h / group_size;
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;
    uint causal_limit = start_pos + row; // inclusive: columns col_lo..=causal_limit
    uint col_lo = (window == 0 || window > causal_limit) ? 0 : causal_limit + 1 - window;

    device const float* q_row = q + row * q_stride + h * head_dim;
    float scale = 1.0 / precise::sqrt(float(head_dim));

    // Online softmax seeded directly from column `col_lo` rather than from
    // an `m = -INFINITY` sentinel, so `m`/`l`/`acc` stay finite throughout.
    // Metal compiles this library with default options, i.e. fast-math
    // enabled, which does not guarantee IEEE-754 special-value semantics
    // such as `exp(-inf) == 0`. Column `col_lo` always exists (`col_lo <=
    // causal_limit`), so the finite seeding is safe.
    device const char* k_row0 = k_i8 + (ulong)col_lo * kv_stride + kv_h * head_dim;
    float k_scale0 = k_scales[col_lo * num_kv_heads + kv_h];
    float dot0 = 0.0;
    for (uint d = 0; d < head_dim; d++) {
        dot0 += q_row[d] * (float(k_row0[d]) * k_scale0);
    }
    float m = dot0 * scale;
    float l = 1.0;
    float acc[256];
    device const char* v_row0 = v_i8 + (ulong)col_lo * kv_stride + kv_h * head_dim;
    float v_scale0 = v_scales[col_lo * num_kv_heads + kv_h];
    for (uint d = 0; d < head_dim; d++) {
        acc[d] = float(v_row0[d]) * v_scale0;
    }

    for (uint col = col_lo + 1; col <= causal_limit; col++) {
        device const char* k_row = k_i8 + (ulong)col * kv_stride + kv_h * head_dim;
        float k_scale = k_scales[col * num_kv_heads + kv_h];
        float dot = 0.0;
        for (uint d = 0; d < head_dim; d++) {
            dot += q_row[d] * (float(k_row[d]) * k_scale);
        }
        float score = dot * scale;

        float new_m = max(m, score);
        float correction = precise::exp(m - new_m);
        float p = precise::exp(score - new_m);
        l = l * correction + p;

        device const char* v_row = v_i8 + (ulong)col * kv_stride + kv_h * head_dim;
        float v_scale = v_scales[col * num_kv_heads + kv_h];
        for (uint d = 0; d < head_dim; d++) {
            acc[d] = acc[d] * correction + p * (float(v_row[d]) * v_scale);
        }
        m = new_m;
    }

    device float* out_row = y + row * q_stride + h * head_dim;
    for (uint d = 0; d < head_dim; d++) {
        out_row[d] = acc[d] / l;
    }
}

// Split-K decode path for `q_len == 1`, where there is no query-row
// parallelism to exploit and the single-pass kernel above would launch only
// `num_heads` threads. Same structure as llama.cpp/ggml-metal's
// `kernel_flash_attn_ext_vec` / `_vec_reduce`: one threadgroup (32 lanes =
// one simdgroup) per (head, split), each lane owning `head_dim/32`
// contiguous elements of Q/K/V and reducing the dot product with
// `simd_sum`. Like that kernel, this shape does not use `simdgroup_matrix`
// — `Q=1` is too thin to fill an 8x8 matrix tile.
constant uint DECODE_SPLIT_K = 8;
constant uint SIMD_WIDTH = 32;

// Phase 1: `num_heads * DECODE_SPLIT_K` threadgroups, each `SIMD_WIDTH`
// lanes wide. A threadgroup processes the strided column set `split_id,
// split_id+DECODE_SPLIT_K, ...` up to `causal_limit`, so the split count
// need not divide `causal_limit+1` evenly. A split whose first column
// already exceeds `causal_limit` contributes nothing and writes
// `partial_l = 0` to mark itself invalid for the reduce kernel to skip.
// `head_dim` need not be a multiple of `SIMD_WIDTH`: the last lane's range
// is clamped and its unused accumulator entries are never written back.
// `window`: same meaning as `causal_self_attention_int8kv_fused`'s — 0 is
// unbounded, otherwise only columns `causal_limit+1-window ..= causal_limit`
// are admitted. A split whose whole strided column set falls below that
// lower bound never seeds (`seeded` stays false, `l` stays its initial
// 0.0), which the phase-2 reduce kernel already treats as an empty partial
// — no separate early-exit path is needed for the windowed case.
kernel void causal_self_attention_int8kv_decode_splitk(
    device const float* q [[buffer(0)]],
    device const char* k_i8 [[buffer(1)]],
    device const float* k_scales [[buffer(2)]],
    device const char* v_i8 [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    device float* partial_acc [[buffer(7)]],
    constant uint& kv_len [[buffer(8)]],
    constant uint& start_pos [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& num_kv_heads [[buffer(11)]],
    constant uint& head_dim [[buffer(12)]],
    constant uint& window [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint split_id = tgid.x;
    uint h = tgid.y;
    if (split_id >= DECODE_SPLIT_K || h >= num_heads) {
        return;
    }

    uint group_size = num_heads / num_kv_heads;
    uint kv_h = h / group_size;
    uint kv_stride = num_kv_heads * head_dim;
    uint causal_limit = start_pos; // q_len == 1, row 0: columns 0..=start_pos
    uint col_lo = (window == 0 || window > causal_limit) ? 0 : causal_limit + 1 - window;

    device const float* q_row = q + h * head_dim; // q_len == 1: no row stride
    float scale = 1.0 / precise::sqrt(float(head_dim));

    // `elems_per_lane` is at most 8 (head_dim <= 256 / SIMD_WIDTH = 32),
    // matching `acc_local`'s size and the single-pass kernel's head_dim cap.
    uint elems_per_lane = (head_dim + SIMD_WIDTH - 1) / SIMD_WIDTH;
    uint lane_start = lane * elems_per_lane;
    uint lane_end = min(lane_start + elems_per_lane, head_dim);

    device float* out_m = partial_m + h * DECODE_SPLIT_K + split_id;
    device float* out_l = partial_l + h * DECODE_SPLIT_K + split_id;
    device float* out_acc = partial_acc + (h * DECODE_SPLIT_K + split_id) * head_dim;

    if (split_id > causal_limit) {
        if (lane == 0) {
            *out_l = 0.0; // empty partial — see doc comment above
        }
        return;
    }

    float m = 0.0;
    float l = 0.0;
    float acc_local[8];
    for (uint i = 0; i < elems_per_lane; i++) {
        acc_local[i] = 0.0;
    }
    bool seeded = false;

    for (uint col = split_id; col <= causal_limit; col += DECODE_SPLIT_K) {
        if (col < col_lo) {
            continue; // outside the window — see doc comment above
        }
        device const char* k_row = k_i8 + (ulong)col * kv_stride + kv_h * head_dim;
        float k_scale = k_scales[col * num_kv_heads + kv_h];
        float partial_dot = 0.0;
        for (uint d = lane_start; d < lane_end; d++) {
            partial_dot += q_row[d] * (float(k_row[d]) * k_scale);
        }
        // `simd_sum` broadcasts the reduction to every lane, so all lanes
        // redundantly compute the same scalar m/l update. That is cheaper
        // than restricting it to lane 0 and re-broadcasting.
        float dot = simd_sum(partial_dot);
        float score = dot * scale;

        device const char* v_row = v_i8 + (ulong)col * kv_stride + kv_h * head_dim;
        float v_scale = v_scales[col * num_kv_heads + kv_h];

        if (!seeded) {
            m = score;
            l = 1.0;
            for (uint i = 0; i < elems_per_lane; i++) {
                uint d = lane_start + i;
                acc_local[i] = d < lane_end ? float(v_row[d]) * v_scale : 0.0;
            }
            seeded = true;
            continue;
        }

        float new_m = max(m, score);
        float correction = precise::exp(m - new_m);
        float p = precise::exp(score - new_m);
        l = l * correction + p;
        for (uint i = 0; i < elems_per_lane; i++) {
            uint d = lane_start + i;
            if (d < lane_end) {
                acc_local[i] = acc_local[i] * correction + p * (float(v_row[d]) * v_scale);
            }
        }
        m = new_m;
    }

    if (lane == 0) {
        *out_m = m;
        *out_l = l;
    }
    for (uint i = 0; i < elems_per_lane; i++) {
        uint d = lane_start + i;
        if (d < lane_end) {
            out_acc[d] = acc_local[i];
        }
    }
}

// Phase 2: one simdgroup per head, merging that head's `DECODE_SPLIT_K`
// partials from phase 1 with the same online-softmax combine formula,
// applied across partials instead of across columns. Partials marked
// `partial_l == 0` (no columns processed) are skipped.
//
// The lanes split `head_dim`, so each holds its slice of the accumulator in
// registers. A thread-per-head version instead needs a private array as wide
// as `head_dim`, which is far too large to stay in registers and spills to
// memory, making the merge cost more than the attention it merges.
//
// `m` and `l` are scalars over the whole head, so every lane recomputes them
// from the same `DECODE_SPLIT_K` values rather than reducing across lanes:
// the reads broadcast, and this keeps the kernel barrier-free.
kernel void causal_self_attention_int8kv_decode_reduce(
    device const float* partial_m [[buffer(0)]],
    device const float* partial_l [[buffer(1)]],
    device const float* partial_acc [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    if (h >= num_heads) {
        return;
    }

    // Registers for this lane's strided slice of the head. The bound matches
    // the largest `head_dim` this kernel accepts (`REDUCE_LANES` * this).
    const uint REDUCE_LANES = 32;
    float acc[8];
    for (uint i = 0; i < 8; i++) {
        acc[i] = 0.0;
    }

    float m = 0.0;
    float l = 0.0;
    bool seeded = false;

    for (uint split_id = 0; split_id < DECODE_SPLIT_K; split_id++) {
        float pl = partial_l[h * DECODE_SPLIT_K + split_id];
        if (pl == 0.0) {
            continue; // empty partial
        }
        float pm = partial_m[h * DECODE_SPLIT_K + split_id];
        device const float* pacc = partial_acc + (h * DECODE_SPLIT_K + split_id) * head_dim;

        if (!seeded) {
            m = pm;
            l = pl;
            for (uint i = 0; i < 8; i++) {
                uint d = lane + i * REDUCE_LANES;
                if (d < head_dim) {
                    acc[i] = pacc[d];
                }
            }
            seeded = true;
            continue;
        }

        float new_m = max(m, pm);
        float correction = precise::exp(m - new_m);
        float p_correction = precise::exp(pm - new_m);
        l = l * correction + pl * p_correction;
        for (uint i = 0; i < 8; i++) {
            uint d = lane + i * REDUCE_LANES;
            if (d < head_dim) {
                acc[i] = acc[i] * correction + pacc[d] * p_correction;
            }
        }
        m = new_m;
    }

    device float* out_row = y + h * head_dim;
    for (uint i = 0; i < 8; i++) {
        uint d = lane + i * REDUCE_LANES;
        if (d < head_dim) {
            out_row[d] = seeded ? acc[i] / l : 0.0;
        }
    }
}

