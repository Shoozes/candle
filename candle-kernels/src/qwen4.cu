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
