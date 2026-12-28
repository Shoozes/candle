// Model-free Windows control. Keep the CUDA runtime's reference until process
// teardown, after the application's explicit driver release on stdin EOF.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda.h>
#include <cublas_v2.h>

static void check(CUresult rc) {
    if (rc != CUDA_SUCCESS) throw int(rc);
}

using Tick = unsigned long long;

static Tick tick() {
    LARGE_INTEGER time{};
    if (!QueryPerformanceCounter(&time)) throw -1;
    return time.QuadPart;
}

// The two fixed requests distinguish a single round trip from sustained
// short packets. Synchronize each marker before reuse. The elapsed stream
// interval is an envelope, never the copy's measured execution time.
static void timed(CUstream stream, CUdeviceptr gpu, unsigned capacity) {
    char plan[65];
    LARGE_INTEGER hz{};
    FILETIME born{}, exited{}, kernel{}, user{};
    if (GetEnvironmentVariableA("CANDLE_COPY_PLAN", plan, 65) != 64 ||
        strspn(plan, "0123456789abcdef") != 64 ||
        !QueryPerformanceFrequency(&hz) || hz.QuadPart != 10000000 ||
        !GetProcessTimes(GetCurrentProcess(), &born, &exited, &kernel, &user)) throw -2;
    const Tick birth = (Tick(born.dwHighDateTime) << 32) | born.dwLowDateTime;
    void *input{}, *output{};
    check(cuMemAllocHost(&input, capacity));
    check(cuMemAllocHost(&output, capacity));
    memset(input, 0x37, capacity);
    CUevent left{}, right{};
    check(cuEventCreate(&left, CU_EVENT_DEFAULT));
    check(cuEventCreate(&right, CU_EVENT_DEFAULT));
    for (unsigned request = 0; request < 2; ++request) {
        if (getchar() != 'X') throw -3;
        const unsigned size = request ? (256u << 10) + 4 : capacity;
        const unsigned pairs = request ? 4096 : 1;
        printf("[\"%s\",%lu,%llu,%u,%u,[", plan, GetCurrentProcessId(), birth, request, size);
        for (unsigned i = 0; i < pairs; ++i) {
            memcpy(input, &i, sizeof(i));
            memcpy(static_cast<char *>(input) + 4, plan, 64);
            for (unsigned direction : {1u, 2u}) {
                const auto lo = tick();
                check(cuEventRecord(left, stream));
                check(cuEventSynchronize(left));
                const auto issued = tick();
                if (direction == 1) check(cuMemcpyHtoDAsync(gpu, input, size, stream));
                else check(cuMemcpyDtoHAsync(output, gpu, size, stream));
                const auto returned = tick();
                check(cuEventRecord(right, stream));
                check(cuEventSynchronize(right));
                const auto hi = tick();
                float ms{};
                check(cuEventElapsedTime(&ms, left, right));
                printf("%s[%u,%u,%llu,%llu,%llu,%llu,%.9g]", (i || direction == 2) ? "," : "",
                       i, direction, lo, issued, returned, hi, double(ms));
            }
            if (memcmp(input, output, size)) throw -4;
        }
        if (puts("]]") < 0 || fflush(stdout)) throw -5;
    }
    check(cuEventDestroy(left));
    check(cuEventDestroy(right));
    check(cuMemFreeHost(output));
    check(cuMemFreeHost(input));
}

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    const bool timing = !strcmp(argv[1], "timed");
    if (!timing && strcmp(argv[1], "driver") && strcmp(argv[1], "runtime")) return 2;
    if (getchar() != 'G') return 3;  // Parent assigned the Windows Job.
    check(cuInit(0));
    int count{};
    check(cuDeviceGetCount(&count));
    if (count != 1) return 4;
    CUdevice dev{};
    CUcontext ctx{}, actual{};
    check(cuDeviceGet(&dev, 0));
    check(cuDevicePrimaryCtxRetain(&ctx, dev));
    check(cuCtxSetCurrent(ctx));
    cublasHandle_t handle{};
    if (timing || !strcmp(argv[1], "runtime")) {
        // As in Candle, the cuBLAS DLL owns the other runtime reference.
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 5;
        check(cuCtxGetCurrent(&actual));
        if (actual != ctx) return 6;
    }
    CUstream stream{};
    CUdeviceptr a{}, b{};
    constexpr unsigned capacity = (8u << 20) + 4;
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    check(cuMemAlloc(&a, capacity));
    check(cuMemAlloc(&b, capacity));
    if (timing) {
        timed(stream, a, capacity);
    } else {
        for (unsigned size : {4u, capacity}) {
            if (getchar() != 'X') return 7;
            std::vector<unsigned char> input(size, 0x37), output(size);
            check(cuMemcpyHtoDAsync(a, input.data(), size, stream));
            check(cuMemcpyDtoDAsync(b, a, size, stream));
            check(cuMemcpyDtoHAsync(output.data(), b, size, stream));
            check(cuStreamSynchronize(stream));
            if (input != output) return 8;
            printf("matched %u\n", size);
            if (fflush(stdout)) return 9;
        }
    }
    if (getchar() != EOF || !feof(stdin)) return 10;
    check(cuMemFree(a));
    check(cuMemFree(b));
    check(cuStreamDestroy(stream));
    if (handle && cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) return 12;
    check(cuDevicePrimaryCtxRelease(dev));
    return 0;
} catch (int rc) {
    fprintf(stderr, "CUDA driver status %d\n", rc);
    return 11;
}
