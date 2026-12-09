// One thread per output row. For GEMV shapes (M=1, one token against a
// [N, K] weight) a simdgroup_matrix tiled GEMM would waste 31/32 of every
// 32x32 tile, so a plain per-row dot product is used instead; see
// gemm_tiled.metal for the tiled path.
#include <metal_stdlib>
using namespace metal;

// y[n] = sum_k x[k] * w[n*k_dim + k] — w is [N, K] row-major (row n
// contiguous), matching the GGUF tensor layout inkwell-gguf reads.
//
// The `n_total` bounds check is required because N can exceed one
// threadgroup's max thread count, so the dispatch spans several
// threadgroups and threads past N would otherwise read/write out of bounds.
kernel void gemv_f32(device const float* x [[buffer(0)]],
                      device const float* w [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      constant uint& k_dim [[buffer(3)]],
                      constant uint& n_total [[buffer(4)]],
                      uint n [[thread_position_in_grid]]) {
    if (n >= n_total) {
        return;
    }
    float acc = 0.0;
    for (uint k = 0; k < k_dim; k++) {
        acc += x[k] * w[n * k_dim + k];
    }
    y[n] = acc;
}

// Batched form of gemv_f32: `x` is [rows, k_dim], `y` is [rows, n_total].
// One dispatch computes every row, avoiding the per-dispatch overhead of
// `rows` separate gemv_f32 encode/commit/wait round trips.
//
// gid.x is the output index (bounds-checked as in gemv_f32); gid.y is the
// row and is in range by construction, since `MetalBackend::matmul` sets
// the grid height to exactly `rows` with 1 thread per threadgroup there.
kernel void gemm_batch_f32(device const float* x [[buffer(0)]],
                            device const float* w [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint& k_dim [[buffer(3)]],
                            constant uint& n_total [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.x;
    uint row = gid.y;
    if (n >= n_total) {
        return;
    }
    device const float* x_row = x + row * k_dim;
    device const float* w_row = w + n * k_dim;
    float acc = 0.0;
    for (uint k = 0; k < k_dim; k++) {
        acc += x_row[k] * w_row[k];
    }
    y[row * n_total + n] = acc;
}
