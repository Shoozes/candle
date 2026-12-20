// Keep one contiguous row of the transposed gated DeltaNet state per warp.
// The pinned GSQ-RCO layout has four FP32 columns per lane. Multiple tokens
// reuse those registers, with a distinct output state for rollback.
extern "C" __global__ void qwen4_scan(
    const float *prev, const float *queries, const float *keys, const float *values,
    const float *beta, const float *decay, float *out, float *next, unsigned tokens,
    unsigned heads, unsigned width) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= heads*width) return;
    const unsigned head = row / width;
    const unsigned base = row * width + lane;
    float s[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        if (32*i < width) s[i] = prev[base+32*i];
    for (unsigned t = 0; t < tokens; ++t) {
        const unsigned idx = t*heads+head;
        const unsigned offset = idx*width+lane;
        const unsigned v = t*heads*width+row;
        float pred = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            if (32*i >= width) break;
            s[i] = __fmul_rn(s[i], decay[idx]);
            pred = __fmaf_rn(s[i], keys[offset+32*i], pred);
        }
        pred = fold_dot(pred);
        const float delta = __fmul_rn(__fsub_rn(values[v], pred), beta[idx]);
        float result = 0;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            if (32*i >= width) break;
            s[i] = __fmaf_rn(keys[offset+32*i], delta, s[i]);
            result = __fmaf_rn(s[i], queries[offset+32*i], result);
        }
        result = fold_dot(result);
        if (!lane) out[v] = result;
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        if (32*i < width) next[base+32*i] = s[i];
}

// GDN's causal filter uses F32 FMA in tap order followed by the GGML
// SiLU polynomial. PLE has its own BF16/F64 convolution contract.
extern "C" __global__ void qwen4_gdn_conv(
    const float *history, const float *taps, float *out, unsigned channels,
    unsigned kernel, unsigned count, unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = 0;
    for (unsigned j = 0; j < kernel; ++j)
        value = __fmaf_rn(history[i+j*channels], taps[(i%channels)*kernel+j], value);
    out[i] = __fdiv_rn(value, __fadd_rn(1.f, iq_exp(__fsub_rn(0.f,value))));
    if (!isfinite(out[i])) atomicExch(bad, 1u);
}

// A warp streams one original key head. Preserve the host's sequential
// mean (F32 square, then F64 addition) before tiling it to value heads.
extern "C" __global__ void qwen4_gdn_norm(
    const float *conv, float *normalized, unsigned stride, unsigned width,
    unsigned heads, unsigned values, unsigned tokens, float eps, float scale) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= heads*tokens) return;
    const unsigned token = row / heads, head = row % heads;
    const unsigned base = token*stride + head*width + lane;
    float data[4];
    double ss = 0;
    for (unsigned i = 0; i < width / 32; ++i) {
        data[i] = conv[base + 32*i];
        const float sq = __fmul_rn(data[i], data[i]);
#pragma unroll
        for (int j = 0; j < 32; ++j)
            ss = __dadd_rn(ss, (double)__shfl_sync(0xffffffff, sq, j));
    }
    const float mean = __double2float_rn(__dmul_rn(ss, __ddiv_rn(1.0, (double)width)));
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(mean, eps)));
    for (unsigned h = head; h < values; h += heads) {
        const unsigned dst = (token*values + h)*width + lane;
        for (unsigned i = 0; i < width / 32; ++i)
            normalized[dst + 32*i] = __fmul_rn(__fmul_rn(data[i], inv), scale);
    }
}

// Keep the convolution channels on the device. The convolution checks
// every output for nonfinite values before advancing the tentative cache.
extern "C" __global__ void qwen4_gdn_split(
    const float *merged, float *qkv, float *gate, unsigned width,
    unsigned channels, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / width, col = i % width;
    if (col < channels) qkv[row * channels + col] = merged[i];
    else gate[row * (width - channels) + (col - channels)] = merged[i];
}

// One warp per recurrent output head. Keep the CPU affine scale (including
// +0), F32 squares, and sequential F64 sum before rounding the inverse.
// The sigmoid is computed on the host while the recurrence is in flight.
extern "C" __global__ void qwen4_gdn_output_gate(
    float *context, const float *gate, const float *norm, const unsigned *conv_bad,
    unsigned rows, unsigned width, float scale, float eps, double reciprocal,
    unsigned *bad) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    if (row == 0 && lane == 0 && *conv_bad) atomicExch(bad, 1u);
    float x[4];
    double ss = 0;
    const unsigned base = row * width + lane;
    for (unsigned i = 0; i < width / 32; ++i) {
        const float raw = context[base + 32*i];
        x[i] = __fadd_rn(__fmul_rn(raw, scale), 0.f);
        if (!isfinite(raw) || !isfinite(x[i])) atomicExch(bad, 1u);
        const float sq = __fmul_rn(x[i], x[i]);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float term = __shfl_sync(0xffffffff, sq, j);
            if (!lane) ss = __dadd_rn(ss, double(term));
        }
    }
    float inv = 0;
    if (!lane) {
        const float mean = __double2float_rn(__dmul_rn(ss, reciprocal));
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
    inv = __shfl_sync(0xffffffff, inv, 0);
    for (unsigned i = 0; i < width / 32; ++i) {
        const unsigned col = lane + 32*i;
        const float result = __fmul_rn(__fmul_rn(__fmul_rn(x[i], inv), norm[col]), gate[base + 32*i]);
        if (!isfinite(result)) {
            atomicExch(bad, 1u);
            context[base + 32*i] = 0.f;
        } else {
            context[base + 32*i] = result;
        }
    }
}
