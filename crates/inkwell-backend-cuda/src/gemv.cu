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
