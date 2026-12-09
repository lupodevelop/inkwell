// GPU-side counterpart of `inkwell_core::kv_cache`'s `quantize_row`: the
// same absmax-per-`head_dim`-group int8 scheme, but appending directly into
// a persistent device buffer at `start_pos`. This lets a decode step's K/V
// output feed the KV-cache append without a host round trip.
//
// One thread per (new row, head-group) pair, with a serial per-thread
// absmax+quantize pass; `head_dim` is small enough that no SIMD reduction
// is warranted.
kernel void kv_quantize_append(
    device const float* new_rows [[buffer(0)]],  // [new_len, dim]
    device int8_t* out_q [[buffer(1)]],           // persistent cache, [capacity, dim]
    device float* out_scales [[buffer(2)]],       // persistent scales, [capacity, dim/head_dim]
    constant uint& new_len [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& start_pos [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.x;
    uint group = gid.y;
    uint groups_per_row = dim / head_dim;
    if (row >= new_len || group >= groups_per_row) {
        return;
    }

    uint in_base = row * dim + group * head_dim;
    float absmax = 0.0f;
    for (uint i = 0; i < head_dim; i++) {
        absmax = max(absmax, fabs(new_rows[in_base + i]));
    }

    uint out_row = start_pos + row;
    uint out_base = out_row * dim + group * head_dim;
    uint scale_idx = out_row * groups_per_row + group;

    if (absmax == 0.0f) {
        for (uint i = 0; i < head_dim; i++) {
            out_q[out_base + i] = 0;
        }
        out_scales[scale_idx] = 0.0f;
        return;
    }

    float scale = absmax / 127.0f;
    float inv_scale = 1.0f / scale;
    for (uint i = 0; i < head_dim; i++) {
        float v = round(new_rows[in_base + i] * inv_scale);
        v = clamp(v, -127.0f, 127.0f);
        out_q[out_base + i] = int8_t(v);
    }
    out_scales[scale_idx] = scale;
}
