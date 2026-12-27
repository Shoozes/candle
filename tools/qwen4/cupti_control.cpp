// Model-free Windows control. Keep the CUDA runtime's reference until process
// teardown, after the application's explicit driver release on stdin EOF.
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda.h>
#include <cublas_v2.h>

static void check(CUresult rc) {
    if (rc != CUDA_SUCCESS) throw int(rc);
}

int main(int argc, char **argv) try {
    if (argc != 2 || (strcmp(argv[1], "driver") && strcmp(argv[1], "runtime"))) return 2;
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
    if (!strcmp(argv[1], "runtime")) {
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
