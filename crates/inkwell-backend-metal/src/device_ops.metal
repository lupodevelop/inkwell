#include <metal_stdlib>
using namespace metal;

kernel void rms_norm_f32(device const float* x [[buffer(0)]],
                         device const float* weight [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& dim [[buffer(3)]],
                         constant uint& rows [[buffer(4)]],
                         constant float& eps [[buffer(5)]],
                         uint row [[thread_position_in_grid]]) {
    if (row >= rows) {
        return;
    }
    device const float* x_row = x + row * dim;
    device float* out_row = out + row * dim;
    float sum_sq = 0.0f;
    for (uint i = 0; i < dim; i++) {
        sum_sq += x_row[i] * x_row[i];
    }
    float inv_rms = 1.0f / precise::sqrt(sum_sq / float(dim) + eps);
    for (uint i = 0; i < dim; i++) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

kernel void add_f32(device const float* lhs [[buffer(0)]],
                    device const float* rhs [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant uint& len [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= len) {
        return;
    }
    out[i] = lhs[i] + rhs[i];
}
