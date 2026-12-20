// The Q4_K and Q5_K minima use distinct reduction orders in Candle's
// AVX2 backend. Keep those rounding points, including the Q5_K scalar sum.
namespace {
__device__ __forceinline__ int k_scale(const Byte *s, int g) {
    return g < 4 ? (s[g] & 63) : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
}

__device__ __forceinline__ int k_min(const Byte *s, int g) {
    return g < 4 ? (s[4+g] & 63) : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
}

// IQ4_NL codebook, ggml 59b716523f1b (see iq4_xs.rs for MIT notice).
__device__ __forceinline__ unsigned iq4_values(unsigned q) {
    // The four bytes can independently select from all 16 signed values.
    unsigned indices = (q & 15) | ((q >> 4) & 240) | ((q >> 8) & 3840) | ((q >> 12) & 61440);
    const unsigned lo = __byte_perm(0xbfad9881, 0xf6eaddcf, indices & 0x7777);
    const unsigned hi = __byte_perm(0x26190d01, 0x71594535, indices & 0x7777);
    const unsigned mask = ((q >> 3) & 0x01010101u) * 255;
    return (hi & mask) | (lo & ~mask);
}

template<int Bytes, int Tile = 1>
__device__ __forceinline__ void apply_dense(
    const Byte *packed, const Activation *input, float *out, unsigned blocks, unsigned rows) {
    const int lane = threadIdx.x % 8;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    float acc[Tile] = {}, offset[Tile] = {};
    if (row < rows) {
        for (unsigned b = 0; b < blocks; ++b) {
            const Byte *w = packed + (size_t(row)*blocks+b)*Bytes;
            const float ws = __half2float(*reinterpret_cast<const __half *>(w));
            int sum[Tile] = {};
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                int values, scale;
                if constexpr (Bytes == 136) { // IQ4_XS
                    const unsigned q = reinterpret_cast<const unsigned *>(w+8+16*g)[lane%4];
                    values = iq4_values(q >> (lane/4*4));
                    const int hi = ((w[2] | (w[3] << 8)) >> (2*g)) & 3;
                    scale = (((w[4+g/2] >> (4*(g%2))) & 15) | (hi << 4)) - 32;
                } else {
                    const Byte *qs = w + (Bytes == 144 ? 16 : 48);
                    const unsigned q = reinterpret_cast<const unsigned *>(qs)[8*(g/2)+lane];
                    values = (q >> (4*(g%2))) & 0x0f0f0f0fu;
                    if constexpr (Bytes == 176) {
                        const unsigned h = reinterpret_cast<const unsigned *>(w+16)[lane];
                        values |= ((h >> g) & 0x01010101u) << 4;
                    }
                    scale = k_scale(w+4, g);
                }
#pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    const Activation &a = input[(size_t(blockIdx.y)*Tile+t)*blocks+b];
                    sum[t] += scale * iq_dot4(values, reinterpret_cast<const int *>(a.values)[8*g+lane]);
                }
            }
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const Activation &a = input[(size_t(blockIdx.y)*Tile+t)*blocks+b];
                const float d = __fmul_rn(a.scale, ws);
                acc[t] = __fmaf_rn(d, float(sum[t]), acc[t]);
                if constexpr (Bytes != 136) {
                    const float dm = __fmul_rn(-a.scale, __half2float(*reinterpret_cast<const __half *>(w+2)));
                    int correction = k_min(w+4,lane) * (a.sums[2*lane]+a.sums[2*lane+1]);
                    correction += __shfl_xor_sync(__activemask(), correction, 1, 8);
                    if constexpr (Bytes == 144) {
                        offset[t] = __fmaf_rn(dm, float(correction), offset[t]);
                    } else {
                        correction += __shfl_xor_sync(__activemask(), correction, 2, 8);
                        correction += __shfl_xor_sync(__activemask(), correction, 4, 8);
                        offset[t] = __fadd_rn(offset[t], __fmul_rn(dm, float(correction)));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if constexpr (Bytes == 144) {
            offset[t] = __fadd_rn(offset[t], __shfl_xor_sync(0xffffffff, offset[t], 4, 8));
            offset[t] = __fadd_rn(offset[t], __shfl_xor_sync(0xffffffff, offset[t], 2, 8));
        }
        const float result = iq_fold(acc[t]);
        if (lane == 0 && row < rows)
            out[(size_t(blockIdx.y)*Tile+t)*rows+row] = Bytes == 136 ? result : __fadd_rn(result, offset[t]);
    }
}
} // namespace

#define QWEN4_DENSE_KERNEL(name, bytes) \
extern "C" __global__ void name(const Byte *w, const Activation *a, float *out, unsigned blocks, unsigned rows) { \
    apply_dense<bytes>(w, a, out, blocks, rows); \
} \
extern "C" __global__ void name##_tile4(const Byte *w, const Activation *a, float *out, unsigned blocks, unsigned rows) { \
    apply_dense<bytes, 4>(w, a, out, blocks, rows); \
}
QWEN4_DENSE_KERNEL(qwen4_q4_k, 144)
QWEN4_DENSE_KERNEL(qwen4_q5_k, 176)
QWEN4_DENSE_KERNEL(qwen4_iq4_xs, 136)
#undef QWEN4_DENSE_KERNEL

// The BF16 projections round the input once and use ggml's 4,2,1
// horizontal reduction. The F32 router uses FMA and a 4,1,2 finish.
extern "C" __global__ void qwen4_bf16(
    const uint16_t *w, const float *x, float *out, unsigned width, unsigned rows) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0;
    for (unsigned i = lane; i < width; i += 32) {
        const unsigned a = __float_as_uint(x[size_t(blockIdx.y)*width+i]);
        const float v = __uint_as_float((a + 0x7fffu + ((a >> 16) & 1)) & 0xffff0000u);
        const float b = __uint_as_float(unsigned(w[size_t(row)*width+i]) << 16);
        sum = __fadd_rn(sum, __fmul_rn(v, b));
    }
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 16));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 8));
    sum = iq_fold(sum);
    if (!lane) out[size_t(blockIdx.y)*rows+row] = sum;
}

extern "C" __global__ void qwen4_router(
    const float *w, const float *x, float *out, unsigned width, unsigned rows) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0;
    for (unsigned i = lane; i < width; i += 32)
        sum = __fmaf_rn(x[size_t(blockIdx.y)*width+i], w[size_t(row)*width+i], sum);
    sum = fold_dot(sum);
    if (!lane) out[size_t(blockIdx.y)*rows+row] = sum;
}
