// Fused dequant + GEMV over still-packed GGML blocks. Compiled by nvrtc
// after iq_tables.cuh, which supplies the IQ codebooks.
//
// One warp per output row. Every format splits into 32-element sub-blocks
// (8 per 256-element super-block, 1 per Q8_0 block); each lane walks the
// row's sub-blocks with a stride of 32 and accumulates `sub · x` with the
// format's `dot` below, then the warp sums its lanes. Working per sub-block
// rather than per block keeps all 32 lanes busy at k = 4096 (128 sub-blocks
// against 16 blocks). `blockIdx.y` picks the input row, so one launch covers
// a whole `[rows, k]` batch: `y[r * n + i] = W[i] · x[r]`.
//
// Each `dot` decodes exactly what inkwell_gguf::dequant decodes, field for
// field, but sums within the sub-block before applying its scale. The result
// matches the CPU reference to float rounding, not bit for bit.
// Blocks are read byte by byte because their sizes (34, 50, 66, 98...) leave
// them unaligned.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float fp16(const u8* p) {
    u16 h = (u16)p[0] | ((u16)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ u32 le32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ void scale_min_k4(int j, const u8* q, float* sc, float* m) {
    if (j < 4) {
        *sc = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// `dot(b, j, x)`: sub-block `j` of the block at `b`, against the 32 inputs
// at `x` that line up with it.

struct Q8_0 {
    static const int BYTES = 34, SUBS = 1;
    __device__ static float dot(const u8* b, int, const float* x) {
        float s = 0.0f;
        for (int l = 0; l < 32; l++) s += (float)(signed char)b[2 + l] * x[l];
        return fp16(b) * s;
    }
};

struct Q4K {
    static const int BYTES = 144, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        const u8* q = b + 16 + (j / 2) * 32;
        int shift = 4 * (j % 2);
        float sc, m;
        scale_min_k4(j, b + 4, &sc, &m);
        float s = 0.0f, xs = 0.0f;
        for (int l = 0; l < 32; l++) {
            s += (float)((q[l] >> shift) & 0xF) * x[l];
            xs += x[l];
        }
        return fp16(b) * sc * s - fp16(b + 2) * m * xs;
    }
};

struct Q5K {
    static const int BYTES = 176, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        const u8* qh = b + 16;
        const u8* q = b + 48 + (j / 2) * 32;
        int shift = 4 * (j % 2);
        u8 hbit = (u8)(1u << j);
        float sc, m;
        scale_min_k4(j, b + 4, &sc, &m);
        float s = 0.0f, xs = 0.0f;
        for (int l = 0; l < 32; l++) {
            s += (float)(((q[l] >> shift) & 0xF) + ((qh[l] & hbit) ? 16 : 0)) * x[l];
            xs += x[l];
        }
        return fp16(b) * sc * s - fp16(b + 2) * m * xs;
    }
};

struct Q6K {
    static const int BYTES = 210, SUBS = 8;
    // Sub-block j covers elements [32j, 32j + 32): half `outer = j / 4`,
    // quarter `q = j % 4` of the reference's two-pass-of-128 loop.
    __device__ static float dot(const u8* b, int j, const float* x) {
        int outer = j / 4, q = j % 4;
        const u8* ql = b + outer * 64 + (q % 2) * 32;
        const u8* qh = b + 128 + outer * 32;
        const signed char* sc = (const signed char*)(b + 192 + outer * 8);
        int lshift = 4 * (q / 2), hshift = 2 * q;
        float s0 = 0.0f, s1 = 0.0f;
        for (int l = 0; l < 16; l++) {
            s0 += (float)((int)(((ql[l] >> lshift) & 0xF) | (((qh[l] >> hshift) & 3) << 4)) - 32) * x[l];
            s1 += (float)((int)(((ql[l + 16] >> lshift) & 0xF) | (((qh[l + 16] >> hshift) & 3) << 4)) - 32) * x[l + 16];
        }
        return fp16(b + 208) * ((float)sc[2 * q] * s0 + (float)sc[1 + 2 * q] * s1);
    }
};

struct IQ2XXS {
    static const int BYTES = 66, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        const u8* chunk = b + 2 + j * 8;
        u32 aux1 = le32(chunk + 4);
        float s = 0.0f;
        for (int l = 0; l < 4; l++) {
            unsigned long long grid = iq2xxs_grid[chunk[l]];
            u8 signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
            for (int i = 0; i < 8; i++) {
                float v = (float)((grid >> (8 * i)) & 0xFF) * x[l * 8 + i];
                s += (signs & kmask_iq2xs[i]) ? -v : v;
            }
        }
        return fp16(b) * (0.5f + (float)(aux1 >> 28)) * 0.25f * s;
    }
};

struct IQ3XXS {
    static const int BYTES = 98, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        const u8* qs = b + 2 + j * 8;
        u32 aux32 = le32(b + 66 + j * 4);
        float s = 0.0f;
        for (int l = 0; l < 4; l++) {
            u32 grid1 = iq3xxs_grid[qs[2 * l]];
            u32 grid2 = iq3xxs_grid[qs[2 * l + 1]];
            u8 signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const float* xl = x + l * 8;
            for (int i = 0; i < 4; i++) {
                float v1 = (float)((grid1 >> (8 * i)) & 0xFF) * xl[i];
                float v2 = (float)((grid2 >> (8 * i)) & 0xFF) * xl[i + 4];
                s += (signs & kmask_iq2xs[i]) ? -v1 : v1;
                s += (signs & kmask_iq2xs[i + 4]) ? -v2 : v2;
            }
        }
        return fp16(b) * (0.5f + (float)(aux32 >> 28)) * 0.5f * s;
    }
};

struct IQ1S {
    static const int BYTES = 50, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        const u8* qs = b + 2 + j * 4;
        u16 qh = (u16)b[34 + j * 2] | ((u16)b[35 + j * 2] << 8);
        float dl = 2.0f * (float)((qh >> 12) & 7) + 1.0f;
        float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        float s = 0.0f, xs = 0.0f;
        for (int l = 0; l < 4; l++) {
            unsigned long long grid = iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7) << 8)];
            for (int i = 0; i < 8; i++) {
                s += (float)(signed char)((grid >> (8 * i)) & 0xFF) * x[l * 8 + i];
                xs += x[l * 8 + i];
            }
        }
        return fp16(b) * dl * (s + delta * xs);
    }
};

struct IQ4XS {
    static const int BYTES = 136, SUBS = 8;
    __device__ static float dot(const u8* b, int j, const float* x) {
        u16 scales_h = (u16)b[2] | ((u16)b[3] << 8);
        int ls = ((b[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((scales_h >> (2 * j)) & 3) << 4);
        const u8* q = b + 8 + j * 16;
        float s = 0.0f;
        for (int l = 0; l < 16; l++) {
            s += (float)kvalues_iq4nl[q[l] & 0xF] * x[l];
            s += (float)kvalues_iq4nl[q[l] >> 4] * x[l + 16];
        }
        return fp16(b) * (float)(ls - 32) * s;
    }
};

// `x[r]` is staged in shared memory once per thread block: read straight
// from global memory, each lane's 32 consecutive floats sit 128 bytes from
// its neighbour's, so every load is 32 separate transactions. Sub-block `i`
// is stored at `xs + 33 * i`; the one-float pad puts the lanes' reads in 32
// different banks.
template <class F>
__device__ void gemv_rows(const float* x, const u8* w, float* y, int k, int n) {
    extern __shared__ float xs[];
    const float* xr = x + (size_t)blockIdx.y * k;
    for (int e = threadIdx.x; e < k; e += blockDim.x) xs[e + e / 32] = xr[e];
    __syncthreads();

    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= n) return;
    int subs = k / 32;
    const u8* wr = w + (size_t)row * (subs / F::SUBS) * F::BYTES;
    float acc = 0.0f;
    for (int i = lane; i < subs; i += 32)
        acc += F::dot(wr + (size_t)(i / F::SUBS) * F::BYTES, i % F::SUBS, xs + 33 * i);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)blockIdx.y * n + row] = acc;
}

#define GEMV(name, F) \
    extern "C" __global__ void name(const float* x, const u8* w, float* y, int k, int n) { gemv_rows<F>(x, w, y, k, n); }

GEMV(gemv_q8_0, Q8_0)
GEMV(gemv_q4_k, Q4K)
GEMV(gemv_q5_k, Q5K)
GEMV(gemv_q6_k, Q6K)
GEMV(gemv_iq2_xxs, IQ2XXS)
GEMV(gemv_iq3_xxs, IQ3XXS)
GEMV(gemv_iq1_s, IQ1S)
GEMV(gemv_iq4_xs, IQ4XS)
