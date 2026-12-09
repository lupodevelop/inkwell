// GPU RoPE, ported field-for-field from
// `inkwell_core::attention::apply_rope_at`; see that function for the two
// pairing styles, which must match the model or positional information is
// silently corrupted rather than producing an error.
//
// One thread per (rotation-pair index `i`, head `h`, token row).
// `precise::sin` / `precise::pow` are used because this library is compiled
// with fast-math and without IEEE-754 guarantees, and an imprecise rotation
// angle would corrupt positional information silently.
kernel void rope_at(
    device float* x [[buffer(0)]],
    constant uint& start_pos [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant float& freq_base [[buffer(5)]],
    constant uint& style [[buffer(6)]], // 0 = Neox (i, i+half_dim), 1 = Norm (2i, 2i+1)
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint h = gid.y;
    uint row = gid.z;
    uint half_dim = head_dim / 2;
    if (i >= half_dim || h >= num_heads || row >= seq_len) {
        return;
    }

    uint stride = num_heads * head_dim;
    uint pos = start_pos + row;
    float pos_f = float(pos);
    float exponent = -2.0f * float(i) / float(head_dim);
    float theta = pos_f * precise::pow(freq_base, exponent);
    float s = precise::sin(theta);
    float c = precise::cos(theta);

    uint base = row * stride + h * head_dim;
    uint idx_a;
    uint idx_b;
    if (style == 0u) {
        idx_a = base + i;
        idx_b = base + i + half_dim;
    } else {
        idx_a = base + 2u * i;
        idx_b = base + 2u * i + 1u;
    }

    float a = x[idx_a];
    float b = x[idx_b];
    x[idx_a] = a * c - b * s;
    x[idx_b] = a * s + b * c;
}
