// Windows-only control for the Qwen4 copy observer. No model or kernels.
// One tagged, pinned round trip on a private stream. The host owns the Job.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <cuda.h>
#include <cupti.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <malloc.h>
#include <mutex>

namespace {
using Tick = unsigned long long;
constexpr unsigned bytes = 128u << 20;
constexpr unsigned page = 65536;
constexpr unsigned max_records = 32;
constexpr size_t buffer_size = 1u << 20;

Tick qpc() {
    LARGE_INTEGER q{};
    if (!QueryPerformanceCounter(&q)) std::abort();
    return q.QuadPart;
}

void check(CUresult result) {
    if (result != CUDA_SUCCESS) throw int(result);
}

void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS) throw 10000 + int(result);
}

void gate(int expected) {
    if (getchar() != expected) throw -1;
}

std::atomic<unsigned> samples{}, requested{};
std::mutex lock;
unsigned completed{}, errors{};
size_t dropped{};
char records[max_records][512]{};
unsigned used{};

uint64_t CUPTIAPI timestamp() {
    ++samples;
    return qpc() * 100;  // Windows 10 MHz checked before registration.
}

void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *limit) {
    *limit = 0;
    *buffer = static_cast<uint8_t *>(_aligned_malloc(buffer_size, 16));
    *size = *buffer ? buffer_size : 0;
    ++requested;
}

void save(CUpti_Activity *activity) {
    if (used >= max_records) {
        ++errors;
        return;
    }
    auto &line = records[used];
    int written = 0;
    if (activity->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
        const auto &v = *reinterpret_cast<CUpti_ActivityMemcpy6 *>(activity);
        written = sprintf_s(line, "[\"copy\",%u,%u,%u,%u,%llu,%llu,%llu,%u,%u,%u,%u,%u,%u,%llu,%u,%llu,%u]",
                            unsigned(v.copyKind), unsigned(v.srcKind), unsigned(v.dstKind), unsigned(v.flags),
                            v.bytes, v.start, v.end, v.deviceId, v.contextId, v.streamId, v.correlationId,
                            v.channelID, unsigned(v.channelType), v.graphNodeId, v.graphId, v.copyCount,
                            unsigned(v.isDeviceLaunched));
    } else if (activity->kind == CUPTI_ACTIVITY_KIND_DRIVER) {
        const auto &v = *reinterpret_cast<CUpti_ActivityAPI *>(activity);
        if (v.cbid != CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2 &&
            v.cbid != CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2 &&
            v.cbid != CUPTI_DRIVER_TRACE_CBID_cuEventRecord) return;
        written = sprintf_s(line, "[\"api\",%u,%llu,%llu,%u,%u,%u,%u]", v.cbid, v.start, v.end,
                            v.processId, v.threadId, v.correlationId, v.returnValue);
    } else if (activity->kind == CUPTI_ACTIVITY_KIND_CUDA_EVENT) {
        const auto &v = *reinterpret_cast<CUpti_ActivityCudaEvent2 *>(activity);
        written = sprintf_s(line, "[\"event\",%u,%u,%u,%u,%u,%llu,%llu]", v.correlationId,
                            v.contextId, v.streamId, v.eventId, v.deviceId, v.deviceTimestamp,
                            v.cudaEventSyncId);
    } else {
        // Resource and overhead records cannot serve as copy evidence.
        return;
    }
    if (written > 0) ++used;
    else ++errors;
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *item = nullptr;
    if (valid) {
        CUptiResult rc;
        while ((rc = cuptiActivityGetNextRecord(buf, valid, &item)) == CUPTI_SUCCESS) save(item);
        if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) ++errors;
    }
    size_t count = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &count) != CUPTI_SUCCESS) ++errors;
    dropped += count;
    ++completed;
    _aligned_free(buf);
}

struct Anchor {
    Tick low{}, stamp{}, high{};
    void read() {
        low = qpc();
        check(cuptiGetTimestamp(&stamp));
        high = qpc();
    }
};

struct Transfer {
    CUevent left{}, right{};
    Anchor before{}, after{};
    float ms{};
    Tick issued{}, returned{}, done{};
    void measure(bool upload, CUstream stream, CUdeviceptr gpu, void *host) {
        check(cuEventCreate(&left, CU_EVENT_DEFAULT));
        check(cuEventCreate(&right, CU_EVENT_DEFAULT));
        before.read();
        check(cuEventRecord(left, stream));
        issued = qpc();
        if (upload) check(cuMemcpyHtoDAsync(gpu, host, bytes, stream));
        else check(cuMemcpyDtoHAsync(host, gpu, bytes, stream));
        returned = qpc();
        check(cuEventRecord(right, stream));
        check(cuEventSynchronize(right));
        done = qpc();
        after.read();
        check(cuEventElapsedTime(&ms, left, right));
    }
    void report() const {
        printf("[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.9g]",
               before.low, before.stamp, before.high, issued, returned, done,
               after.low, after.stamp, after.high, double(ms));
    }
    void close() const {
        check(cuEventDestroy(left));
        check(cuEventDestroy(right));
    }
};

void hash(unsigned char *data, char (&hex)[65]) {
    BCRYPT_ALG_HANDLE alg{};
    unsigned char digest[32]{};
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) throw -2;
    auto status = BCryptHash(alg, nullptr, 0, data, bytes, digest, sizeof(digest));
    if (BCryptCloseAlgorithmProvider(alg, 0) != 0 || status != 0) throw -2;
    for (unsigned i = 0; i < 32; ++i) sprintf_s(hex + 2 * i, 3, "%02x", unsigned(digest[i]));
}
} // namespace

int main(int argc, char **argv) try {
    static_assert(sizeof(void *) == 8 && CUPTI_API_VERSION == 130300);
    LARGE_INTEGER hz{};
    if (argc != 2 || strlen(argv[1]) != 32 || strspn(argv[1], "0123456789abcdef") != 32 ||
        GetFileType(GetStdHandle(STD_INPUT_HANDLE)) != FILE_TYPE_PIPE ||
        !QueryPerformanceFrequency(&hz) || hz.QuadPart != 10000000) return 2;
    gate('G'); // Parent identified this process inside its Job.
    uint32_t version = 0;
    check(cuptiGetVersion(&version));
    if (version != CUPTI_API_VERSION) return 3;
    check(cuptiActivityRegisterTimestampCallback(timestamp));
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnableCudaEventDeviceTimestamps(1));
    constexpr CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_MEMCPY,
                                          CUPTI_ACTIVITY_KIND_CUDA_EVENT};
    for (auto kind : kinds) check(cuptiActivityEnable(kind));
    check(cuInit(0));
    int count = 0, driver = 0;
    check(cuDriverGetVersion(&driver));
    check(cuDeviceGetCount(&count));
    if (count != 1) return 4;
    CUdevice dev{};
    CUuuid uuid{};
    Tick luid{};
    unsigned mask{};
    check(cuDeviceGet(&dev, 0));
    check(cuDeviceGetUuid(&uuid, dev));
    check(cuDeviceGetLuid(reinterpret_cast<char *>(&luid), &mask, dev));
    CUcontext ctx{};
    CUstream stream{};
    check(cuDevicePrimaryCtxRetain(&ctx, dev));
    check(cuCtxSetCurrent(ctx));
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    uint32_t device_id{}, context_id{}, stream_id{};
    check(cuptiGetDeviceId(ctx, &device_id));
    check(cuptiGetContextId(ctx, &context_id));
    check(cuptiGetStreamIdEx(ctx, stream, 0, &stream_id));

    CUdeviceptr gpu{};
    void *input{}, *output{};
    check(cuMemAlloc(&gpu, bytes));
    check(cuMemAllocHost(&input, bytes));
    check(cuMemAllocHost(&output, bytes));
    auto src = static_cast<unsigned char *>(input);
    for (unsigned offset = 0; offset < bytes; offset += page) {
        for (unsigned k = 0; k < page; k += 32) memcpy(src + offset + k, argv[1], 32);
        memcpy(src + offset, &offset, sizeof(offset));
    }
    memset(output, 0, bytes);
    check(cuCtxSynchronize());
    printf("[\"armed\",\"%s\",%lu,%llu,%u,\"", argv[1], GetCurrentProcessId(), luid, mask);
    for (char ch : uuid.bytes) printf("%02x", unsigned(static_cast<unsigned char>(ch)));
    printf("\",%u,%d,%u,%u,%u,%u]\n", version, driver, device_id, context_id, stream_id, bytes);
    fflush(stdout);
    gate('C');

    Transfer upload, download;
    upload.measure(true, stream, gpu, input);
    download.measure(false, stream, gpu, output);
    check(cuCtxSynchronize());
    bool equal = memcmp(input, output, bytes) == 0;
    char sha[65]{};
    hash(static_cast<unsigned char *>(output), sha);
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    for (auto kind : kinds) check(cuptiActivityDisable(kind));
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    size_t remaining{};
    check(cuptiActivityGetNumDroppedRecords(nullptr, 0, &remaining));
    {
        std::lock_guard<std::mutex> guard(lock);
        printf("[\"measured\",\"%s\",%u,\"%s\",", argv[1], equal ? bytes : 0u, sha);
        upload.report();
        putchar(',');
        download.report();
        printf(",[%u,%u,%zu,%u,%u],[", requested.load(), completed, dropped + remaining,
               errors, samples.load());
        for (unsigned i = 0; i < used; ++i) printf("%s%s", i ? "," : "", records[i]);
        puts("]]");
        fflush(stdout);
    }
    gate('E'); // Keep the process and stream alive across post-copy PDH samples.
    upload.close();
    download.close();
    check(cuMemFreeHost(input));
    check(cuMemFreeHost(output));
    check(cuMemFree(gpu));
    check(cuStreamDestroy(stream));
    check(cuCtxSetCurrent(nullptr));
    check(cuDevicePrimaryCtxRelease(dev));
    return equal ? 0 : 5;
} catch (int code) {
    fprintf(stderr, "CUDA copy control failed: %d\n", code);
    return 1;
}
