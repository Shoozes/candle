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

// The same short convolution accepts BF16 sample bits without widening
// the transfer. Conversion is exact, and the accumulation order is unchanged.
extern "C" __global__ void qwen4_conv_bf16(
    const uint16_t *samples, const float *taps, float *out, uint32_t total,
    uint32_t channels, uint32_t kernel, uint32_t dilation) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    double sum = 0;
    for (size_t k = 0; k < kernel; ++k) {
        const float x = __uint_as_float(uint32_t(samples[i + k * dilation * channels]) << 16);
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

// A tile owns up to four activation columns for one expert. Keep a
// route-to-output index so grouping cannot change the final summation order.
template<int Bytes, int Tile = 1>
__device__ __forceinline__ void iq_project(
    const Byte * __restrict__ packed, const int * __restrict__ grid,
    const uint32_t * __restrict__ ids, const Activation * __restrict__ input,
    float * __restrict__ out, unsigned blocks, unsigned rows, unsigned reuse,
    const unsigned * __restrict__ plan = nullptr) {
    if constexpr (Tile > 1) {
        if (blockIdx.y >= plan[0]) return;
    }
    const unsigned lane = threadIdx.x % 8;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    unsigned route[Tile], start[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        route[t] = Tile == 1 ? blockIdx.y : plan[1 + blockIdx.y * Tile + t];
        // Every tile starts with a real route. Redirect padding to that
        // column once, then suppress its store outside the packed dot.
        const unsigned column = Tile > 1 && route[t] == 0xffffffffu ? route[0] : route[t];
        start[t] = column / reuse * blocks;
    }
    const unsigned octet = lane / 2;
    const unsigned half = lane / 4;
    float acc[Tile] = {}, delta_acc[Tile] = {};
    if (row < rows) {
        const size_t base = (size_t(ids[route[0]]) * rows + row) * blocks;
        for (unsigned b = 0; b < blocks; ++b) {
            const Byte *w = packed + (base + b) * Bytes;
            unsigned bits;
            if constexpr (Bytes == 56) {
                bits = (w[49] >> 4) | (w[51] & 240) | ((w[53] & 240) << 4) | ((w[55] & 240) << 8);
            } else {
                bits = unsigned(w[0]) | unsigned(w[1]) << 8;
            }
            const float d = __half2float(__ushort_as_half(bits));
            int sum[Tile] = {}, delta[Tile] = {};
#pragma unroll
            for (unsigned g = 0; g < 8; ++g) {
                const unsigned i = 4*g + octet;
                unsigned code, signs, group;
                int values, offset;
                if constexpr (Bytes == 56) { // IQ1_M
                    const unsigned flags = w[32+i/2] >> (4*(i%2));
                    code = w[i] | ((flags & 7) << 8);
                    const unsigned p = 48 + (g & ~1u);
                    group = ((w[p] | (w[p+1] << 8)) >> (6*(g%2)+3*half)) & 7;
                    values = grid[2*code + lane%2];
                    offset = (flags & 8) ? -1 : 1;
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
#pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    const auto &a = input[start[t]+b];
                    const int x = reinterpret_cast<const int *>(a.values)[8*g+lane];
                    sum[t] += iq_dot4(values, x) * int(2*group+1);
                    if constexpr (Bytes == 56)
                        delta[t] += iq_dot4(0x01010101, x) * int(2*group+1) * offset;
                }
            }
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float scale = __fmul_rn(d, input[start[t]+b].scale);
                acc[t] = __fmaf_rn(scale, float(sum[t]), acc[t]);
                if constexpr (Bytes == 56)
                    delta_acc[t] = __fmaf_rn(scale, float(delta[t]), delta_acc[t]);
            }
        }
    }
    constexpr float factor = Bytes == 98 ? 0.25f : (Bytes == 56 || Bytes == 110 ? 1.f : 0.125f);
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (Tile > 1 && route[t] == 0xffffffffu) continue;
        float result = __fmul_rn(iq_fold(acc[t]), factor);
        if constexpr (Bytes == 56)
            result = __fadd_rn(result, __fmul_rn(0.125f, iq_fold(delta_acc[t])));
        if (lane == 0 && row < rows) out[size_t(route[t])*rows + row] = result;
    }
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
} \
extern "C" __global__ void name##_tile(const Byte *w, const int *grid, const uint32_t *ids, \
    const Activation *a, float *out, unsigned blocks, unsigned rows, unsigned reuse, const unsigned *plan) { \
    iq_project<bytes, 4>(w, grid, ids, a, out, blocks, rows, reuse, plan); \
}
QWEN4_IQ_KERNEL(qwen4_iq1_m, 56)
QWEN4_IQ_KERNEL(qwen4_iq2_xxs, 66)
QWEN4_IQ_KERNEL(qwen4_iq2_xs, 74)
QWEN4_IQ_KERNEL(qwen4_iq2_s, 82)
QWEN4_IQ_KERNEL(qwen4_iq3_xxs, 98)
QWEN4_IQ_KERNEL(qwen4_iq3_s, 110)
#undef QWEN4_IQ_KERNEL

// One bounded block builds a compact tile list shared by gate, up and
// down. Atomics place indices only. Every route still writes its own row.
extern "C" __global__ void qwen4_iq_tiles(const unsigned *ids, unsigned *plan, unsigned count) {
    __shared__ unsigned sizes[256], offsets[256], tiles;
    const unsigned e = threadIdx.x;
    sizes[e] = 0;
    if (e == 0) tiles = 0;
    __syncthreads();
    for (unsigned r = e; r < count; r += blockDim.x) atomicAdd(&sizes[ids[r]], 1u);
    __syncthreads();
    const unsigned n = sizes[e];
    const unsigned groups = (n + 3) / 4;
    const unsigned first = 1 + 4 * atomicAdd(&tiles, groups);
    offsets[e] = first;
    sizes[e] = 0;
    for (unsigned i = n; i < groups*4; ++i) plan[first+i] = 0xffffffffu;
    __syncthreads();
    if (e == 0) plan[0] = tiles;
    for (unsigned r = e; r < count; r += blockDim.x) {
        const unsigned expert = ids[r];
        const unsigned slot = offsets[expert] + atomicAdd(&sizes[expert], 1u);
        plan[slot] = r;
    }
}

// One warp per token. Rank the rounded probabilities, not logits: ggml
// can collapse two different scores to the same F32 probability.
extern "C" __global__ void qwen4_route_topk(
    const float *logits, unsigned *ids, float *weights, unsigned experts, unsigned k) {
    const unsigned lane = threadIdx.x;
    logits += blockIdx.x * experts;
    ids += blockIdx.x * k;
    weights += blockIdx.x * k;
    __shared__ float sums[32];
    float value[8];
    float peak = -__uint_as_float(0x7f800000u);
    bool valid = true;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned id = i*32 + lane;
        value[i] = id < experts ? logits[id] : -__uint_as_float(0x7f800000u);
        valid &= id >= experts || isfinite(value[i]);
        peak = fmaxf(peak, value[i]);
    }
    if (!__all_sync(0xffffffff, valid)) {
        // Keep indices safe even on error. The final readback rejects NaN.
        for (unsigned i = lane; i < k; i += 32) {
            ids[i] = 0;
            weights[i] = __uint_as_float(0x7fc00000u);
        }
        return;
    }
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        value[i] = i*32 + lane < experts ? iq_exp(__fsub_rn(value[i], peak)) : 0.f;
        const float sum = iq_fold(value[i]);
        if (lane%8 == 0) sums[i*4 + lane/8] = sum;
    }
    __syncwarp();
    float inv = 0.f;
    if (lane == 0) {
        double total = 0;
        for (unsigned i = 0; i < experts/8; ++i) total += double(sums[i]);
        inv = __double2float_rn(__ddiv_rn(1., total));
    }
    inv = __shfl_sync(0xffffffff, inv, 0);
    // The high word sorts nonnegative F32. The low word prefers lower IDs.
    unsigned long long rank[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned id = i*32 + lane;
        const unsigned bits = __float_as_uint(__fmul_rn(value[i], inv));
        rank[i] = id < experts ? (static_cast<unsigned long long>(bits) << 32) | ~id : 0;
    }
    double total = 0;
    for (unsigned j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) best = max(best, rank[i]);
        for (int d = 16; d; d >>= 1)
            best = max(best, __shfl_xor_sync(0xffffffff, best, d));
        const float probability = __uint_as_float(unsigned(best >> 32));
        if (lane == 0) {
            ids[j] = ~unsigned(best);
            weights[j] = probability;
        }
        total += double(probability);
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            if (rank[i] == best) rank[i] = 0;
    }
    __syncwarp();
    const float normalizer = fmaxf(__double2float_rn(total), 0x1p-14f);
    for (unsigned i = lane; i < k; i += 32) weights[i] = __fdiv_rn(weights[i], normalizer);
}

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

// The shared router's host sigmoid is already rounded to F32. Fold the
// shared result into the routed result in the original multiply/add order.
extern "C" __global__ void qwen4_join_experts(
    float *shared, const float *routed, const float *scales,
    unsigned width, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    shared[i] = __fadd_rn(routed[i], __fmul_rn(shared[i], scales[i / width]));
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

// Qwen4 hyper-connection pre-gate. Keep stream order and separate F32
// multiply/add rounding. Copy the injection tail unchanged for host sigmoid.
extern "C" __global__ void qwen4_mix_streams(
    const float *x, const float *gate, float *out, unsigned hidden,
    unsigned streams, unsigned mixed, unsigned tail, unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mixed) {
        if (i - mixed < tail) out[i] = gate[mixed * streams + (i - mixed)];
        return;
    }
    const unsigned base = (i / hidden) * hidden * streams + i % hidden;
    float sum = 0.0f;
    bool repair = false;
    for (unsigned j = 0; j < streams; ++j) {
        const unsigned k = base + j * hidden;
        // The Windows host expf can round differently near F32 midpoints.
        // Reserve 1/256 ulp on either side, then replay the whole column
        // in stream order on the host if its sigmoid could change.
        const double exact = exp(-double(gate[k]));
        const float e = __double2float_rn(exact);
        const unsigned low = unsigned(__double_as_longlong(exact)) & 0x1fffffffu;
        if (low >= 0x0fe00000u && low <= 0x10200000u && e > 0.f && isfinite(e)) {
            const float adjacent = __uint_as_float(__float_as_uint(e) + (low < 0x10000000u ? 1u : -1u));
            repair |= __fdiv_rn(1.f, __fadd_rn(adjacent, 1.f)) != __fdiv_rn(1.f, __fadd_rn(e, 1.f));
        }
        const float w = __fdiv_rn(1.f, __fadd_rn(e, 1.f));
        sum = __fadd_rn(sum, __fmul_rn(x[k], w));
    }
    out[i] = __fmul_rn(sum, __fdiv_rn(1.f, float(streams)));
    if (repair) {
        float *header = out + mixed + tail;
        const unsigned slot = atomicAdd(reinterpret_cast<unsigned *>(header), 1u);
        if (slot < capacity) {
            float *record = header + 1 + slot * (streams + 1);
            record[0] = __uint_as_float(i);
            for (unsigned j = 0; j < streams; ++j) record[1+j] = gate[base+j*hidden];
        }
    }
}

// Apply sparse host-expf repairs before the adjacent expert consumes the mix.
extern "C" __global__ void qwen4_patch_mix(
    float *output, const unsigned *records, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[records[2*i]] = __uint_as_float(records[2*i+1]);
}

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
