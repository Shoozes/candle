// Grouped queries and immutable page indirection follow the Qwen4-Exp
// attention design in mistral.rs 3de766de. Use Candle's original positions,
// GGML F32 lanes and F64 softmax denominator in place of online softmax.
namespace {
__device__ __forceinline__ float fold_dot(float sum) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 16));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 8));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 4));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 1));
    return __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 2));
}

template<typename T>
__device__ __forceinline__ const T *kv_row(
    const uint64_t *pages, unsigned pos, unsigned head, unsigned heads,
    unsigned width, unsigned page_rows, unsigned value) {
    const auto *page = reinterpret_cast<const T *>(pages[2*(pos/page_rows)+value]);
    return page + ((pos%page_rows)*heads+head)*width;
}
// A packed Q8_0 head contains one 34-byte block per 32 channels.
// Keep the query and both accumulation orders identical to the F32 path.
template<>
__device__ __forceinline__ const uint8_t *kv_row<uint8_t>(
    const uint64_t *pages, unsigned pos, unsigned head, unsigned heads,
    unsigned width, unsigned page_rows, unsigned value) {
    const auto *page = reinterpret_cast<const uint8_t *>(pages[2*(pos/page_rows)+value]);
    return page + ((pos%page_rows)*heads+head)*(width/32)*34;
}

template<typename T>
__device__ __forceinline__ float kv_channel(const T *row, unsigned col) {
    return float(row[col]);
}

__device__ __forceinline__ float kv_channel(const uint8_t *row, unsigned col) {
    const auto *block = row + (col/32)*34;
    const float scale = __half2float(__ushort_as_half(block[0] | (unsigned(block[1]) << 8)));
    return __fmul_rn(scale, float(static_cast<int8_t>(block[2+col%32])));
}
} // namespace

// Keep the softmax's original eight-lane folds, even for sparse rows.
template<typename T>
__device__ __forceinline__ void qsa_scores(
    const float *query, const uint64_t *pages, const uint32_t *groups, float *scores,
    unsigned pitch, unsigned qheads, unsigned kvheads, unsigned width,
    unsigned page_rows, float scale) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned pos = blockIdx.x * (blockDim.x/32) + threadIdx.x/32;
    const unsigned row = blockIdx.y;
    if (pos >= pitch) return;
    const unsigned head = row % qheads / (qheads/kvheads);
    float score = -__uint_as_float(0x7f800000u);
    const unsigned entry = groups[(row/qheads)*(pitch/4+5)+pos/8];
    if (entry & (1u << (pos%8))) {
        const unsigned key_pos = (entry >> 8) + pos%8;
        const auto *key = kv_row<T>(pages, key_pos, head, kvheads, width, page_rows, 0);
        float dot = 0;
        for (unsigned j = lane; j < width; j += 32)
            dot = __fmaf_rn(query[row*width+j], kv_channel(key, j), dot);
        score = __fmul_rn(fold_dot(dot), scale);
        if (!isfinite(score)) score = __uint_as_float(0x7fffffff);
    }
    if (lane == 0) scores[row*pitch+pos] = score;
}

extern "C" __global__ void qwen4_qsa_scores(
    const float *query, const uint64_t *pages, const uint32_t *groups, float *scores,
    unsigned pitch, unsigned qheads, unsigned kvheads, unsigned width,
    unsigned page_rows, float scale) {
    qsa_scores<float>(query, pages, groups, scores, pitch, qheads, kvheads, width, page_rows, scale);
}

extern "C" __global__ void qwen4_qsa_scores_f16(
    const float *query, const uint64_t *pages, const uint32_t *groups, float *scores,
    unsigned pitch, unsigned qheads, unsigned kvheads, unsigned width,
    unsigned page_rows, float scale) {
    qsa_scores<__half>(query, pages, groups, scores, pitch, qheads, kvheads, width, page_rows, scale);
}

extern "C" __global__ void qwen4_qsa_scores_q8_0(
    const float *query, const uint64_t *pages, const uint32_t *groups, float *scores,
    unsigned pitch, unsigned qheads, unsigned kvheads, unsigned width,
    unsigned page_rows, float scale) {
    qsa_scores<uint8_t>(query, pages, groups, scores, pitch, qheads, kvheads, width, page_rows, scale);
}

extern "C" __global__ void qwen4_qsa_softmax(float *scores, unsigned pitch) {
    extern __shared__ float partial[];
    scores += blockIdx.x * pitch;
    const unsigned i = threadIdx.x;
    float m = -__uint_as_float(0x7f800000u);
    for (unsigned j = i; j < pitch; j += blockDim.x) m = fmaxf(m, scores[j]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (i%32 == 0) partial[i/32] = m;
    __syncthreads();
    m = partial[i%(blockDim.x/32)];
    for (int d = blockDim.x/64; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    __syncthreads();
    // Each occupied group of eight contributes one rounded term.
    for (unsigned j = i; j < pitch; j += blockDim.x) {
        float v = scores[j] == -__uint_as_float(0x7f800000u) ? 0.f : iq_exp(__fsub_rn(scores[j], m));
        scores[j] = v;
        v = iq_fold(v);
        if (i%8 == 0) partial[j/8] = v;
    }
    __syncthreads();
    if (i == 0) {
        double total = 0;
        for (unsigned j = 0; j < pitch/8; ++j) total += double(partial[j]);
        partial[0] = __double2float_rn(__ddiv_rn(1.0, total));
    }
    __syncthreads();
    for (unsigned j = i; j < pitch; j += blockDim.x)
        scores[j] = __fmul_rn(scores[j], partial[0]);
}

// One block per 16 channels. The bucket for the original eight
// position lanes holds (position / 32, score / 8, mask) in source order.
template<typename T>
__device__ __forceinline__ void qsa_values(
    const float *scores, const uint64_t *pages, const uint32_t *groups,
    float *out, unsigned pitch, unsigned qheads, unsigned kvheads,
    unsigned width, unsigned page_rows, unsigned past, unsigned shift) {
    __shared__ float sums[32][17];
    const unsigned col = blockIdx.x*16 + threadIdx.x%16;
    const unsigned lane = threadIdx.x/16;
    const unsigned row = blockIdx.y;
    const unsigned head = row % qheads / (qheads/kvheads);
    const unsigned visible = past + row/qheads + 1;
    // Host bounds the compact score field before launch (11 to 13 bits).
    const unsigned group_mask = (1u << (shift-8)) - 1u;
    const unsigned *index = groups + (row/qheads)*(pitch/4+5) + pitch/8;
    float sum = 0.f;
    unsigned next = 0;
    const unsigned end = index[lane/8+1];
    for (unsigned j = index[lane/8]; j < end; ++j) {
        const unsigned entry = index[j];
        if (entry & (1u << (lane%8))) {
            const unsigned base = (entry >> shift)*32;
            const unsigned pos = ((entry >> 8)&group_mask)*8 + lane%8;
            // A masked gap contributes +0, including the final padding.
            if (base > next) sum = __fadd_rn(sum, 0.f);
            const auto *v = kv_row<T>(pages, base+lane, head, kvheads, width, page_rows, 1);
            sum = __fmaf_rn(kv_channel(v, col), scores[row*pitch+pos], sum);
            next = base + 32;
        }
    }
    sums[lane][threadIdx.x%16] = next < visible ? __fadd_rn(sum, 0.f) : sum;
    __syncthreads();
    const unsigned channel = threadIdx.x/32;
    const float value = fold_dot(sums[threadIdx.x%32][channel]);
    if (threadIdx.x%32 == 0) out[row*width+blockIdx.x*16+channel] = value;
}

extern "C" __global__ void qwen4_qsa_values(
    const float *scores, const uint64_t *pages, const uint32_t *groups,
    float *out, unsigned pitch, unsigned qheads, unsigned kvheads,
    unsigned width, unsigned page_rows, unsigned past, unsigned shift) {
    qsa_values<float>(scores, pages, groups, out, pitch, qheads, kvheads, width, page_rows, past, shift);
}

extern "C" __global__ void qwen4_qsa_values_f16(
    const float *scores, const uint64_t *pages, const uint32_t *groups,
    float *out, unsigned pitch, unsigned qheads, unsigned kvheads,
    unsigned width, unsigned page_rows, unsigned past, unsigned shift) {
    qsa_values<__half>(scores, pages, groups, out, pitch, qheads, kvheads, width, page_rows, past, shift);
}

extern "C" __global__ void qwen4_qsa_values_q8_0(
    const float *scores, const uint64_t *pages, const uint32_t *groups,
    float *out, unsigned pitch, unsigned qheads, unsigned kvheads,
    unsigned width, unsigned page_rows, unsigned past, unsigned shift) {
    qsa_values<uint8_t>(scores, pages, groups, out, pitch, qheads, kvheads, width, page_rows, past, shift);
}

// Apply the already rounded host sigmoid to resident attention values. The
// status word travels with the final projection, including when a nonfinite
// context would otherwise be hidden by a zero gate or packed activation.
extern "C" __global__ void qwen4_qsa_gate(
    float *context, const float *gate, unsigned count, unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = context[i], y = gate[i];
    const float result = __fmul_rn(x, y);
    if (!isfinite(x) || !isfinite(y) || !isfinite(result)) {
        atomicExch(bad, 1u);
        context[i] = 0.f;
    } else {
        context[i] = result;
    }
}
