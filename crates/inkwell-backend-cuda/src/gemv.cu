// One thread per output row — same shape as inkwell-backend-metal's
// gemv.metal, same reasoning: this is a GEMV (M=1, one token against a
// router weight), not the batched-M case a tiled GEMM is built for.
extern "C" __global__ void gemv_f32(const float* x, const float* w, float* y, int k_dim, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float acc = 0.0f;
        for (int k = 0; k < k_dim; k++) {
            acc += x[k] * w[row * k_dim + k];
        }
        y[row] = acc;
    }
}

// `y = w · x` with each output an unfused, left-to-right f32 sum starting
// from -0.0: bit-identical to the host's `iter().map(a * b).sum()`. One
// thread per row; a warp owns 32 rows and stages each 32x32 tile of `w` in
// shared memory, so the global reads stay coalesced while every thread
// still consumes its own row strictly in order. Launch with 32 threads per
// block and ceil(n / 32) blocks.
extern "C" __global__ void matvec_exact_f32(const float* x, const float* w, float* y, int k_dim, int n) {
    __shared__ float tile[32][33];
    int row0 = blockIdx.x * 32;
    int lane = threadIdx.x;
    float acc = -0.0f;
    for (int j0 = 0; j0 < k_dim; j0 += 32) {
        int col = j0 + lane;
        for (int r = 0; r < 32; r++) {
            int row = row0 + r;
            tile[r][lane] = (row < n && col < k_dim) ? w[(size_t)row * k_dim + col] : 0.0f;
        }
        __syncwarp();
        int len = min(32, k_dim - j0);
        for (int jj = 0; jj < len; jj++) acc = __fadd_rn(acc, __fmul_rn(x[j0 + jj], tile[lane][jj]));
        __syncwarp();
    }
    if (row0 + lane < n) y[row0 + lane] = acc;
}

// In place: gate[i] = silu(gate[i]) * up[i], silu(g) = g / (1 + exp(-g)) as
// in inkwell_core::silu. `expf` can differ from the host's `exp` in the
// last bit, so this matches the host to rounding, not bit for bit.
extern "C" __global__ void swiglu_f32(float* gate, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}
