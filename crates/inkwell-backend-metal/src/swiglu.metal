#include <metal_stdlib>
using namespace metal;

// Gate/up and the following down projection stay in one command buffer. The
// explicit precise exp matches the CPU reference closely enough for logits
// stability while avoiding fast-math differences around large gate values.
kernel void swiglu_f32(device const float* gate [[buffer(0)]],
                        device const float* up [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant uint& n_total [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n_total) {
        return;
    }
    float g = gate[i];
    float sigmoid = 1.0f / (1.0f + precise::exp(-g));
    out[i] = g * sigmoid * up[i];
}

// Reduces the routed expert outputs [expert_count, output_dim] with the
// router weights. This is deliberately a separate final dispatch: the
// preceding expert kernels already write a contiguous output matrix, so the
// reduction needs no extra intermediate layout or host round trip.
kernel void weighted_sum_experts_f32(
    device const float* expert_outputs [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& expert_count [[buffer(3)]],
    constant uint& output_dim [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= output_dim) {
        return;
    }
    float acc = 0.0f;
    for (uint expert = 0; expert < expert_count; expert++) {
        acc += weights[expert] * expert_outputs[expert * output_dim + i];
    }
    out[i] = acc;
}
