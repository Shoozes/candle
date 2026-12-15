#include <cuda_fp16.h>
#include <stdint.h>

// Single-sequence variant of the PLE algorithm in mistral.rs 3de766de.
// Input is oldest-first raw history followed by the current tokens. The next
// history is staged separately until the decoder commits the entire chunk.
extern "C" __global__ void qwen4_hash(
    const uint32_t *ids, const uint64_t *multipliers, const uint64_t *sizes,
    const uint64_t *offsets, uint64_t *rows, uint32_t *next,
    uint32_t count, uint32_t history, uint32_t group, uint32_t eos) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < history) next[i] = ids[count + i];
    if (i >= count) return;
    const size_t t = history + i;
    uint64_t hash = ids[t] * multipliers[0];
    bool cut = false;
    for (size_t j = 1; j <= history; ++j) {
        const uint32_t prev = ids[t - j];
        cut |= prev == eos;
        hash ^= (cut ? eos : prev) * multipliers[j];
        for (size_t k = 0; k < group; ++k) {
            const size_t h = (j - 1) * group + k;
            rows[i * history * group + h] = hash % sizes[h] + offsets[h];
        }
    }
}

// GGUF PLE receives the already rounded samples, including the history.
// Match the short BF16 dot before the CPU applies SiLU and the residual.
extern "C" __global__ void qwen4_conv(
    const float *samples, const float *taps, float *out, uint32_t total,
    uint32_t channels, uint32_t kernel, uint32_t dilation) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    double sum = 0;
    for (size_t k = 0; k < kernel; ++k) {
        const float x = samples[i + k * dilation * channels];
        sum += double(__fmul_rn(x, taps[(i % channels) * kernel + k]));
    }
    out[i] = float(sum);
}

// The Q6_K head uses GGML Q8_K activation rounding, including the sign of
// the first maximum. One thread per activation block, reused by all rows.
struct Activation {
    float scale;
    signed char values[256];
    int16_t sums[16];
};

extern "C" __global__ void qwen4_encode(const float *x, Activation *out, uint32_t blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    x += b * 256;
    float peak = 0;
    for (int i = 0; i < 256; ++i)
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    const float inv = peak == 0 ? 0 : __fdiv_rn(-127.f, peak);
    out[b].scale = peak == 0 ? 0 : __fdiv_rn(1.f, inv);
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int j = g * 16; j < (g + 1) * 16; ++j) {
            const int a = __float2int_rn(__fmul_rn(x[j], inv));
            out[b].values[j] = a;
            sum += a;
        }
        out[b].sums[g] = sum;
    }
}

static_assert(sizeof(Activation) == 292, "Q8_K layout");

// A warp owns one Q8_K block. Reduce the original index along with the
// magnitude so ties across vector iterations retain the CPU scale sign.
extern "C" __global__ void qwen4_warp_encode(const float *x, Activation *out, unsigned blocks) {
    const unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    const unsigned lane = threadIdx.x % 32;
    x += size_t(b) * 256;
    float v[8], peak = 0;
    unsigned first = 256;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned j = i * 32 + lane;
        v[i] = x[j];
        if (fabsf(v[i]) > fabsf(peak)) { peak = v[i]; first = j; }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, peak, d);
        const unsigned index = __shfl_xor_sync(0xffffffff, first, d);
        if (fabsf(other) > fabsf(peak) || (fabsf(other) == fabsf(peak) && index < first)) {
            peak = other;
            first = index;
        }
    }
    const float inv = peak == 0 ? 0 : __fdiv_rn(-127.f, peak);
    if (!lane) out[b].scale = peak == 0 ? 0 : __fdiv_rn(1.f, inv);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        int value = __float2int_rn(__fmul_rn(v[i], inv));
        out[b].values[i * 32 + lane] = value;
#pragma unroll
        for (int d = 8; d; d >>= 1)
            value += __shfl_xor_sync(0xffffffff, value, d, 16);
        if (!(lane % 16)) out[b].sums[2 * i + lane / 16] = value;
    }
}

extern "C" __global__ void qwen4_head(
    const unsigned char *packed, const Activation *input, float *out,
    uint32_t blocks, uint32_t rows) {
    const int lane = threadIdx.x % 8;
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 8;
    float acc = 0;
    if (row < rows) {
        for (size_t b = 0; b < blocks; ++b) {
            const unsigned char *w = packed + (row * blocks + b) * 210;
            const signed char *scale = reinterpret_cast<const signed char *>(w + 192);
            const Activation &a = input[size_t(blockIdx.y) * blocks + b];
            // Match the AVX2 lane order including the paired zero-point correction.
            int sum = -32 * (scale[2*lane] * a.sums[2*lane] +
                             scale[2*lane+1] * a.sums[2*lane+1]);
            for (int group = 0; group < 8; ++group) {
                int dot = 0;
                for (int i = 4*lane; i < 4*lane+4; ++i) {
                    const int lo = w[(group / 4) * 64 + (group % 2) * 32 + i];
                    const int hi = w[128 + (group / 4) * 32 + i];
                    const int v = ((lo >> ((group & 2) * 2)) & 15)
                                | (((hi >> ((group % 4) * 2)) & 3) << 4);
                    dot += v * int(a.values[group * 32 + i]);
                }
                sum += scale[group * 2 + lane / 4] * dot;
            }
            const float d = __half2float(*reinterpret_cast<const __half *>(w + 208));
            acc = __fmaf_rn(__fmul_rn(d, a.scale), float(sum), acc);
        }
    }
    for (int delta = 4; delta; delta >>= 1)
        acc += __shfl_xor_sync(0xffffffff, acc, delta, 8);
    if (lane == 0 && row < rows) out[size_t(blockIdx.y)*rows + row] = acc;
}

// Indexed MMVQ and packed signs follow ggml-cuda at 59b716523f1b (MIT,
// Copyright (c) 2023-2026 The ggml authors, see
// candle-core/src/quantized/iq_codebooks/LICENSE). Unlike Q8_1 MMVQ we
// preserve the CPU Q8_K scales and eight partial sums across all blocks.
namespace {
using Byte = unsigned char;

__device__ __forceinline__ int iq_dot4(int a, int b) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, 0);
#else
    int result = 0;
    for (int i = 0; i < 4; ++i)
        result += int(int8_t(a >> (8*i))) * int(int8_t(b >> (8*i)));
    return result;
#endif
}

__device__ __forceinline__ unsigned iq_word(const Byte *p) {
    // XXS metadata may be only two-byte aligned.
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

__device__ __forceinline__ int iq_signed(int magnitude, unsigned signs) {
    const unsigned mask = (((signs & 15u) * 0x00204081u) & 0x01010101u) * 255u;
    return __vsub4(magnitude ^ mask, mask);
}

__device__ __forceinline__ unsigned iq_parity(unsigned bits) {
    bits &= 127;
    return bits | ((__popc(bits) & 1) << 7);
}

__device__ __forceinline__ float iq_fold(float v) {
#pragma unroll
    for (int delta = 4; delta; delta >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, delta, 8));
    return v;
}

// Byte sizes uniquely identify the six admitted wire layouts.
template<int Bytes>
__device__ __forceinline__ void iq_project(
    const Byte * __restrict__ packed, const int * __restrict__ grid,
    const uint32_t * __restrict__ ids, const Activation * __restrict__ input,
    float * __restrict__ out, unsigned blocks, unsigned rows, unsigned reuse) {
    const unsigned lane = threadIdx.x % 8;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    const unsigned route = blockIdx.y;
    const unsigned octet = lane / 2;
    const unsigned half = lane / 4;
    float acc = 0, delta_acc = 0;
    if (row < rows) {
        const size_t base = (size_t(ids[route]) * rows + row) * blocks;
        input += (route / reuse) * blocks;
        for (unsigned b = 0; b < blocks; ++b) {
            const Byte *w = packed + (base + b) * Bytes;
            const Activation &a = input[b];
            unsigned bits;
            if constexpr (Bytes == 56) {
                bits = (w[49] >> 4) | (w[51] & 240) | ((w[53] & 240) << 4) | ((w[55] & 240) << 8);
            } else {
                bits = unsigned(w[0]) | unsigned(w[1]) << 8;
            }
            const float scale = __fmul_rn(__half2float(__ushort_as_half(bits)), a.scale);
            int sum = 0, delta = 0;
#pragma unroll
            for (unsigned g = 0; g < 8; ++g) {
                const unsigned i = 4*g + octet;
                const int x = reinterpret_cast<const int *>(a.values)[8*g+lane];
                unsigned code, signs, group;
                int values;
                if constexpr (Bytes == 56) { // IQ1_M
                    const unsigned flags = w[32+i/2] >> (4*(i%2));
                    code = w[i] | ((flags & 7) << 8);
                    const unsigned p = 48 + (g & ~1u);
                    group = ((w[p] | (w[p+1] << 8)) >> (6*(g%2)+3*half)) & 7;
                    values = grid[2*code + lane%2];
                    delta += iq_dot4(0x01010101, x) * int(2*group+1) * ((flags & 8) ? -1 : 1);
                } else {
                    if constexpr (Bytes == 66) { // IQ2_XXS
                        const unsigned meta = iq_word(w+6+8*g);
                        code = 2*w[2+8*g+octet] + lane%2;
                        signs = iq_parity(meta >> (7*octet));
                        group = meta >> 28;
                    } else if constexpr (Bytes == 74) { // IQ2_XS
                        const unsigned pair = w[2+2*i] | (w[3+2*i] << 8);
                        code = 2*(pair & 511) + lane%2;
                        signs = iq_parity(pair >> 9);
                        group = (w[66+g] >> (4*half)) & 15;
                    } else if constexpr (Bytes == 82) { // IQ2_S
                        code = 2*(w[2+i] | (((w[66+g] >> (2*octet)) & 3) << 8)) + lane%2;
                        signs = w[34+i];
                        group = (w[74+g] >> (4*half)) & 15;
                    } else if constexpr (Bytes == 98) { // IQ3_XXS
                        const unsigned meta = iq_word(w+66+4*g);
                        code = w[2+8*g+lane];
                        signs = iq_parity(meta >> (7*octet));
                        group = meta >> 28;
                    } else { // IQ3_S
                        static_assert(Bytes == 110);
                        code = w[2+8*g+lane] | (((w[66+g] >> lane) & 1) << 8);
                        signs = w[74+i];
                        group = (w[106+g/2] >> (4*(g%2))) & 15;
                    }
                    values = iq_signed(grid[code], signs >> (4*(lane%2)));
                }
                sum += iq_dot4(values, x) * int(2*group+1);
            }
            acc = __fmaf_rn(scale, float(sum), acc);
            if constexpr (Bytes == 56)
                delta_acc = __fmaf_rn(scale, float(delta), delta_acc);
        }
    }
    constexpr float factor = Bytes == 98 ? 0.25f : (Bytes == 56 || Bytes == 110 ? 1.f : 0.125f);
    float result = __fmul_rn(iq_fold(acc), factor);
    if constexpr (Bytes == 56)
        result = __fadd_rn(result, __fmul_rn(0.125f, iq_fold(delta_acc)));
    if (lane == 0 && row < rows) out[size_t(route)*rows + row] = result;
}

// Same polynomial, range split and rounding points as layer_math::ggml_avx2_exp.
__device__ __forceinline__ float iq_exp(float x) {
    const float shift = __uint_as_float(0x4b400000);
    const float z = __fmaf_rn(x, __uint_as_float(0x3fb8aa3b), shift);
    const float n = __fsub_rn(z, shift);
    if (fabsf(n) > 192.f) return n < 0 ? 0.f : __uint_as_float(0x7f800000);
    const float b = __fmaf_rn(-n, __uint_as_float(0x35bfbe8e), __fmaf_rn(-n, __uint_as_float(0x3f317200), x));
    const float u = __fmul_rn(b, b);
    const float hi = __fmaf_rn(__uint_as_float(0x3c072010), b, __uint_as_float(0x3d2b9f17));
    const float lo = __fmaf_rn(__uint_as_float(0x3e2aaf33), b, __uint_as_float(0x3efffedb));
    const float j = __fmaf_rn(__fmaf_rn(hi, u, lo), u, __fmul_rn(__uint_as_float(0x3f7ffff6), b));
    const unsigned exponent = __float_as_uint(z) << 23;
    if (fabsf(n) > 126.f) {
        const unsigned split = n < 0 ? 0x82000000u : 0;
        const float scale = __uint_as_float(exponent - split);
        return __fmul_rn(__fmaf_rn(scale, j, scale), __uint_as_float(0x7f000000u + split));
    }
    const float scale = __uint_as_float(exponent + 0x3f800000u);
    return __fmaf_rn(j, scale, scale);
}
} // namespace

#define QWEN4_IQ_KERNEL(name, bytes) \
extern "C" __global__ void name(const Byte *w, const int *grid, const uint32_t *ids, \
    const Activation *a, float *out, unsigned blocks, unsigned rows, unsigned reuse) { \
    iq_project<bytes>(w, grid, ids, a, out, blocks, rows, reuse); \
}
QWEN4_IQ_KERNEL(qwen4_iq1_m, 56)
QWEN4_IQ_KERNEL(qwen4_iq2_xxs, 66)
QWEN4_IQ_KERNEL(qwen4_iq2_xs, 74)
QWEN4_IQ_KERNEL(qwen4_iq2_s, 82)
QWEN4_IQ_KERNEL(qwen4_iq3_xxs, 98)
QWEN4_IQ_KERNEL(qwen4_iq3_s, 110)
#undef QWEN4_IQ_KERNEL

extern "C" __global__ void qwen4_iq_swiglu(float *gate, const float *up, unsigned count, unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = gate[i];
    const float value = __fmul_rn(__fdiv_rn(x, __fadd_rn(1.f, iq_exp(__fsub_rn(0.f, x)))), up[i]);
    if (!isfinite(value)) atomicExch(bad, 1u);
    gate[i] = isfinite(value) ? value : 0.f;
}

extern "C" __global__ void qwen4_iq_combine(
    const float *down, const float *weights, float *out, unsigned width, unsigned k, const unsigned *bad) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const unsigned start = blockIdx.y * k;
    float sum = __fmul_rn(down[start*width+col], weights[start]);
    for (unsigned i = start+1; i < start+k; ++i)
        sum = __fadd_rn(sum, __fmul_rn(down[i*width+col], weights[i]));
    out[blockIdx.y*width+col] = *bad ? __uint_as_float(0x7fc00000u) : sum;
}

#include "qwen4_attention.cuh"
#include "qwen4_dense.cuh"
#include "qwen4_scan.cuh" // recurrent scan and causal GDN filter

// Q8_0 with eight ordered partials. Each aligned input block occupies
// nine words. Keep the half-rounded scale and pack four signed bytes per
// dot operation, sharing the encoded input across both shared projections.
namespace {
__device__ __forceinline__ void encode_q8(float value, unsigned *out) {
    float peak = fabsf(value);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const int code = peak == 0.f ? 0 :
        __float2int_rn(__fmul_rn(value, __fdiv_rn(127.f, peak)));
    const unsigned lane = threadIdx.x % 32;
    if (lane == 0)
        *out = __float_as_uint(__half2float(__float2half_rn(__fdiv_rn(peak, 127.f))));
    reinterpret_cast<int8_t *>(out+1)[lane] = int8_t(code);
}
} // namespace

extern "C" __global__ void qwen4_q8_encode(
    const float *input, unsigned *packed, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) encode_q8(input[i], packed + (i/32)*9);
}

// The two admitted forms are SiLU(gate) * up and SiLU(low / streams).
// During the latter, copy the trailing injection logits directly into the
// readback buffer after the high projection. Host sigmoid stays unchanged.
extern "C" __global__ void qwen4_q8_activate_encode(
    const float *gate, const float *up, unsigned *packed, float *output,
    unsigned rank, unsigned extra, unsigned count, unsigned offset, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / rank;
    const float x = extra ? __fadd_rn(__fmul_rn(gate[i + row*extra], scale), 0.f) : gate[i];
    const float y = __fdiv_rn(x, __fadd_rn(1.f, iq_exp(__fsub_rn(0.f, x))));
    encode_q8(extra ? y : __fmul_rn(y, up[i]), packed + (i/32)*9);
    const unsigned col = i % rank;
    if (col < extra)
        output[offset + row*extra+col] = gate[row*(rank+extra)+rank+col];
}

namespace {
// Blocks are 34 bytes. Each four-code group is aligned to two bytes.
__device__ __forceinline__ unsigned q8_codes(const unsigned char *p, unsigned lane) {
    const auto *v = reinterpret_cast<const uint16_t *>(p + 2) + 2*lane;
    return unsigned(v[0]) | (unsigned(v[1]) << 16);
}
} // namespace

extern "C" __global__ void qwen4_q8_project(
    const unsigned char *weights, const unsigned *input, float *out,
    unsigned blocks, unsigned rows) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    const unsigned lane = threadIdx.x%8;
    float acc = 0.f;
    if (row < rows) {
        const auto *w = weights + size_t(row)*blocks*34;
        const auto *x = input + size_t(blockIdx.y)*blocks*9;
#pragma unroll 4
        for (unsigned b = 0; b < blocks; ++b) {
            const auto *p = w + size_t(b)*34;
            const float wd = __half2float(*reinterpret_cast<const half *>(p));
            const float d = __fmul_rn(wd, __uint_as_float(x[b*9]));
            const int dot = iq_dot4(q8_codes(p, lane), x[b*9+lane+1]);
            acc = __fmaf_rn(d, float(dot), acc);
        }
    }
    const float sum = iq_fold(acc);
    if (lane == 0 && row < rows) out[blockIdx.y*rows+row] = sum;
}

// At decode, one warp reads four consecutive blocks of a long row.
// Broadcast the integer dots and scales, keeping the original eight FMA
// chains in increasing block order. Only the first group writes a result.
extern "C" __global__ void qwen4_q8_long(
    const unsigned char *weights, const unsigned *input, float *out,
    unsigned blocks, unsigned rows) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 8;
    const unsigned group = (threadIdx.x % 32) / 8;
    weights += size_t(row)*blocks*34;
    input += size_t(blockIdx.y)*blocks*9;
    float acc = 0.f;
#pragma unroll 4
    for (unsigned b = 0; b < blocks; b += 4) {
        const auto *p = weights + size_t(b+group)*34;
        const auto *x = input + (b+group)*9;
        const float wd = __half2float(*reinterpret_cast<const half *>(p));
        const float d = __fmul_rn(wd, __uint_as_float(x[0]));
        const float dot = float(iq_dot4(q8_codes(p, lane), x[lane+1]));
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned src = lane + j*8;
            acc = __fmaf_rn(__shfl_sync(0xffffffff, d, src),
                            __shfl_sync(0xffffffff, dot, src), acc);
        }
    }
    const float sum = iq_fold(acc);
    if (threadIdx.x % 32 == 0) out[blockIdx.y*rows+row] = sum;
}

// In a full tile, two adjacent Q8_0 blocks form 17 aligned words. Reuse
// those words across four prompt rows, with an independent sum per row.
extern "C" __global__ void qwen4_q8_tile(
    const unsigned char *weights, const unsigned *input, float *out,
    unsigned blocks, unsigned rows) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    const unsigned lane = threadIdx.x % 8;
    float acc[4] = {};
    if (row < rows) {
        weights += size_t(row)*blocks*34;
        input += size_t(blockIdx.y)*4*blocks*9;
#pragma unroll 2
        for (unsigned b = 0; b < blocks; b += 2) {
            const auto *p = reinterpret_cast<const unsigned *>(weights + size_t(b)*34);
            const float d0 = __half2float(__ushort_as_half(uint16_t(p[0])));
            const float d1 = __half2float(__ushort_as_half(uint16_t(p[8] >> 16)));
            const unsigned w0 = (p[lane] >> 16) | (p[lane+1] << 16);
            const unsigned w1 = p[lane+9];
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const auto *x = input + (t*blocks+b)*9;
                const float a = __fmul_rn(d0, __uint_as_float(x[0]));
                const float c = __fmul_rn(d1, __uint_as_float(x[9]));
                acc[t] = __fmaf_rn(a, float(iq_dot4(w0, x[lane+1])), acc[t]);
                acc[t] = __fmaf_rn(c, float(iq_dot4(w1, x[lane+10])), acc[t]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
        const float sum = iq_fold(acc[t]);
        if (lane == 0 && row < rows) out[(blockIdx.y*4+t)*rows+row] = sum;
    }
}
