// Tiled f16 GEMM using Apple's simdgroup_matrix units. Inputs are `half`
// because those units only accelerate `simdgroup_half8x8` /
// `simdgroup_bfloat8x8`, not `simdgroup_float8x8`; `MetalBackend` converts
// f32 weights and activations to f16 before dispatch.
//
// One simdgroup computes a 32x32 output tile as a 4x4 grid of 8x8
// accumulators. `A` is `[M, K]` row-major; `W` is `[N, K]` row-major (row
// `n` contiguous, the layout inkwell-gguf dequantizes into). No transpose
// pass is needed: `simdgroup_load`'s `transpose_matrix` flag reads a
// `[N, K]`-row-major sub-block as if it were `[K, N]`.
//
// Requires `K % 8 == 0`, `N % 32 == 0` and `M % 32 == 0`. The kernel does no
// bounds-checking on any dimension; `MetalBackend::matmul` pads the row
// count up to a multiple of 32 and discards the padding rows.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define TILE 32

kernel void gemm_tiled_f16(device const half* A [[buffer(0)]],
                            device const half* W [[buffer(1)]],
                            device float* C [[buffer(2)]],
                            constant uint& N [[buffer(3)]],
                            constant uint& K [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]]) {
    const uint row0 = tg.y * TILE;
    const uint col0 = tg.x * TILE;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < K; k += 8) {
        simdgroup_half8x8 a[4], b[4];
        for (uint i = 0; i < 4; i++)
            simdgroup_load(a[i], A + (row0 + i * 8) * K + k, K);
        for (uint j = 0; j < 4; j++)
            simdgroup_load(b[j], W + (col0 + j * 8) * K + k, K, ulong2(0, 0), true);
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }

    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], C + (row0 + i * 8) * N + col0 + j * 8, N);
}
