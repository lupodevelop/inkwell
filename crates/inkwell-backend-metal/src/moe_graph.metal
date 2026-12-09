#include <metal_stdlib>
using namespace metal;

// Destinations use token-major routing rank. Gather/scatter only move f32 bits;
// the existing expert and weighted-sum kernels retain their arithmetic.
kernel void moe_graph_gather(
    device const float* input [[buffer(0)]],
    device const uint* destinations [[buffer(1)]],
    device float* gathered [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& slots [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count * dim) return;
    gathered[i] = input[(destinations[i / dim] / slots) * dim + i % dim];
}

kernel void moe_graph_scatter(
    device const float* output [[buffer(0)]],
    device const uint* destinations [[buffer(1)]],
    device float* parts [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count * dim) return;
    parts[destinations[i / dim] * dim + i % dim] = output[i];
}

// Reuse the staged codebook for gate and up, then apply the existing SwiGLU
// expression before storing. Reduction order and f32 precision are unchanged.
kernel void moe_graph_gate_up(
    device const float* x [[buffer(0)]],
    device const uchar* gate [[buffer(1)]],
    device const uchar* up [[buffer(2)]],
    device float* activated [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_total [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup ulong grid_s[2048];
    uint tid = uint(sgitg) * 32u + uint(tiisg);
    for (uint i = tid; i < 2048u; i += uint(nsg) * 32u) grid_s[i] = iq1s_grid[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tgid.y;
    if (e >= count) return;
    const float4 g = moe_graph_iq1s_dot(x + ulong(e) * k_dim, gate,
        k_dim, n_total, tgid, tiisg, sgitg, nsg, grid_s);
    const float4 u = moe_graph_iq1s_dot(x + ulong(e) * k_dim, up,
        k_dim, n_total, tgid, tiisg, sgitg, nsg, grid_s);
    if (tiisg == 0) {
        const uint first = (tgid.x * nsg + sgitg) * 4;
        for (uint row = 0; row < 4 && first + row < n_total; ++row) {
            float sigmoid = 1.0f / (1.0f + precise::exp(-g[row]));
            activated[e * n_total + first + row] = g[row] * sigmoid * u[row];
        }
    }
}
