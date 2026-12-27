// Opt-in NVIDIA CUPTI profiler for the Windows Qwen4 diagnostic child only.
// Register at driver initialization. Do not call CUDA, issue extra commands
// or use an exit hook. Drain once while the application still owns the context.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda.h>
#include <cupti.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <malloc.h>

namespace {
using Tick = unsigned long long;
constexpr unsigned buffer_bytes = 2u << 20;
FILE *out{};
std::atomic<unsigned> requests{}, completions{}, failures{}, callbacks{}, copies{}, apis{};
std::atomic<Tick> lost{}, stamps{};
std::atomic<bool> closing{};

Tick qpc() {
    LARGE_INTEGER value{};
    if (!QueryPerformanceCounter(&value)) ++failures;
    return value.QuadPart;
}

uint64_t CUPTIAPI now_ns() {
    ++stamps;
    return qpc() * 100;
}

bool ok(CUptiResult code) {
    if (code == CUPTI_SUCCESS) return true;
    ++failures;
    return false;
}

// One complete line per write, including when a CUPTI worker delivers
// buffered activities concurrently with the issuing application's thread.
void emit(const char *line) {
    if (fputs(line, out) == EOF || (closing && fflush(out))) ++failures;
}

void anchor(const char *name) {
    Tick stamp{};
    const Tick before = qpc();
    ok(cuptiGetTimestamp(&stamp));
    const Tick after = qpc();
    char line[192];
    sprintf_s(line, "[\"%s\",%llu,%llu,%llu]\n", name, before, stamp, after);
    emit(line);
}

void CUPTIAPI allocate(uint8_t **buf, size_t *size, size_t *limit) {
    ++requests;
    *limit = 0;
    *buf = static_cast<uint8_t *>(_aligned_malloc(buffer_bytes, 16));
    *size = *buf ? buffer_bytes : 0;
    if (!*buf) ++failures;
}

void activity(CUpti_Activity *record) {
    char line[512];
    switch (record->kind) {
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
        const auto &m = *reinterpret_cast<CUpti_ActivityMemcpy6 *>(record);
        ++copies;
        sprintf_s(line, "[\"gpu\",%u,%u,%u,%u,%llu,%u,%u,%u,%u,%llu,%llu,%u,%u,%llu,%u,%llu,%u]\n",
                  m.correlationId, m.deviceId, m.contextId, m.streamId, m.bytes, unsigned(m.copyKind),
                  unsigned(m.srcKind), unsigned(m.dstKind), unsigned(m.flags), m.start, m.end,
                  m.channelID, unsigned(m.channelType), m.graphNodeId, m.graphId, m.copyCount,
                  unsigned(m.isDeviceLaunched));
        break;
    }
    case CUPTI_ACTIVITY_KIND_DRIVER: {
        const auto &a = *reinterpret_cast<CUpti_ActivityAPI *>(record);
        ++apis;
        sprintf_s(line, "[\"api\",%u,%u,%u,%u,%llu,%llu,%u]\n", a.correlationId, a.cbid,
                  a.processId, a.threadId, a.start, a.end, a.returnValue);
        break;
    }
    case CUPTI_ACTIVITY_KIND_DEVICE: {
        const auto &v = *reinterpret_cast<CUpti_ActivityDevice6 *>(record);
        char uuid[33]{};
        for (unsigned i = 0; i < sizeof(v.uuid.bytes); ++i)
            sprintf_s(uuid + i*2, 3, "%02x", unsigned(static_cast<unsigned char>(v.uuid.bytes[i])));
        sprintf_s(line, "[\"device\",%u,\"%s\",%u,%u]\n", v.id, uuid, v.computeCapabilityMajor,
                  v.computeCapabilityMinor);
        break;
    }
    case CUPTI_ACTIVITY_KIND_CONTEXT: {
        const auto &ctx = *reinterpret_cast<CUpti_ActivityContext4 *>(record);
        sprintf_s(line, "[\"context\",%u,%u,%llu,%u]\n", ctx.contextId, ctx.deviceId,
                  ctx.processId, unsigned(ctx.nullStreamId));
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY2:
        ++failures; // Peer copies are outside the single-device contract.
        return;
    default:
        return;
    }
    emit(line);
}

void drops(CUcontext ctx, uint32_t stream) {
    size_t count{};
    ok(cuptiActivityGetNumDroppedRecords(ctx, stream, &count));
    lost += count;
}

void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t used) {
    if (used) {
        CUpti_Activity *item{};
        CUptiResult status;
        while ((status = cuptiActivityGetNextRecord(buf, used, &item)) == CUPTI_SUCCESS)
            activity(item);
        if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) ++failures;
    }
    drops(ctx, stream);
    _aligned_free(buf);
    ++completions;
}

// Read the requested byte count at the driver boundary independently of
// device activity. No pointers, tensor contents or model text are logged.
size_t requested_bytes(CUpti_CallbackId id, const void *params) {
    switch (id) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2:
        return static_cast<const cuMemcpyHtoD_v2_params *>(params)->ByteCount;
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2:
        return static_cast<const cuMemcpyHtoDAsync_v2_params *>(params)->ByteCount;
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2:
        return static_cast<const cuMemcpyDtoH_v2_params *>(params)->ByteCount;
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2:
        return static_cast<const cuMemcpyDtoHAsync_v2_params *>(params)->ByteCount;
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2:
        return static_cast<const cuMemcpyDtoD_v2_params *>(params)->ByteCount;
    case CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2:
        return static_cast<const cuMemcpyDtoDAsync_v2_params *>(params)->ByteCount;
    default:
        ++failures;
        return 0;
    }
}

void CUPTIAPI driver(void *, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *data) {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
    const auto &cb = *static_cast<const CUpti_CallbackData *>(data);
    const bool enter = cb.callbackSite == CUPTI_API_ENTER;
    char line[256];
    if (id == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2 ||
        id == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease) {
        if (enter) {
            const bool first = !closing.exchange(true);
            sprintf_s(line, "[\"release\",%u,%u,%llu]\n", cb.correlationId, id, qpc());
            emit(line);
            // The runtime DLL can release its reference during Windows teardown.
            // Never wait on CUPTI there. Keep driver callbacks live to detect
            // late work and observe the actual return from each release.
            if (!first || id != CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2) return;
            sprintf_s(line, "[\"flush\",%u,%llu]\n", cb.correlationId, qpc());
            emit(line);
            const auto rc = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
            const Tick flushed = qpc();
            ok(rc);
            sprintf_s(line, "[\"flushed\",%u,%u,%llu]\n", cb.correlationId, unsigned(rc), flushed);
            emit(line);
            drops(nullptr, 0);
            anchor("end");
            sprintf_s(line, "[\"drain\",%u,%llu,%u,%u,%u,%u,%u,%llu,%u,%llu]\n",
                      cb.correlationId, qpc(), callbacks.load(), apis.load(), copies.load(),
                      requests.load(), completions.load(), lost.load(), failures.load(), stamps.load());
        } else {
            sprintf_s(line, "[\"released\",%u,%u,%u,%llu,%u,%u,%u,%u,%u,%llu,%u]\n",
                      cb.correlationId, id, unsigned(*static_cast<const CUresult *>(cb.functionReturnValue)),
                      qpc(), callbacks.load(), apis.load(), copies.load(), requests.load(), completions.load(),
                      lost.load(), failures.load());
        }
        emit(line);
    } else if (id == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain && !enter) {
        sprintf_s(line, "[\"retain\",%u,%u,%llu]\n", cb.correlationId,
                  unsigned(*static_cast<const CUresult *>(cb.functionReturnValue)), qpc());
        emit(line);
    } else if (strncmp(cb.functionName, "cuMemcpy", 8) == 0) {
        if (enter) {
            if (closing) {
                ++failures;
                emit("[\"late_copy\"]\n");
            }
            *cb.correlationData = qpc();
            return;
        }
        const Tick returned = qpc();
        ++callbacks;
        sprintf_s(line, "[\"call\",%u,%u,%u,%lu,%zu,%llu,%llu,%u]\n", cb.correlationId,
                  id, cb.contextUid, GetCurrentThreadId(), requested_bytes(id, cb.functionParams),
                  *cb.correlationData, returned, unsigned(*static_cast<const CUresult *>(cb.functionReturnValue)));
        emit(line);
    }
}

bool loaded(const wchar_t *name, const wchar_t *variable) {
    const HMODULE module = GetModuleHandleW(name);
    wchar_t path[1024], expected[1024];
    const DWORD n = GetEnvironmentVariableW(variable, expected, 1024);
    return module && n && n < 1024 && GetModuleFileNameW(module, path, 1024) == n
           && _wcsicmp(path, expected) == 0;
}
} // namespace

extern "C" __declspec(dllexport) int InitializeInjection() {
    static_assert(sizeof(void *) == 8 && CUPTI_API_VERSION == 130300);
    static std::atomic<bool> initialized{};
    if (initialized.exchange(true)) return 1;
    wchar_t path[1024];
    char tag[65];
    LARGE_INTEGER hz{};
    FILETIME born{}, ended{}, kernel{}, user{};
    DWORD n = GetEnvironmentVariableW(L"CANDLE_COPY_LOG", path, 1024);
    if (!n || n >= 1024 || GetEnvironmentVariableA("CANDLE_COPY_PLAN", tag, 65) != 64 ||
        strspn(tag, "0123456789abcdef") != 64 ||
        !loaded(L"cupti_worker.dll", L"CUDA_INJECTION64_PATH") ||
        !loaded(L"cupti64_2026.2.0.dll", L"CANDLE_COPY_CUPTI") ||
        !QueryPerformanceFrequency(&hz) || hz.QuadPart != 10000000 ||
        !GetProcessTimes(GetCurrentProcess(), &born, &ended, &kernel, &user) ||
        _wfopen_s(&out, path, L"wbx") != 0) return 0;
    const Tick birth = (Tick(born.dwHighDateTime) << 32) | born.dwLowDateTime;
    uint32_t version{};
    if (!ok(cuptiGetVersion(&version)) || version != CUPTI_API_VERSION) return 0;
    fprintf(out, "[\"open\",\"%s\",%lu,%llu,%u,%lld,%llu]\n", tag, GetCurrentProcessId(),
            birth, version, hz.QuadPart, qpc());
    CUpti_SubscriberHandle subscriber{};
    ok(cuptiSubscribe(&subscriber, driver, nullptr));
    ok(cuptiActivityRegisterTimestampCallback(now_ns));
    ok(cuptiActivityRegisterCallbacks(allocate, collect));
    ok(cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API));
    for (unsigned cbid = CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2;
         cbid <= CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2; ++cbid)
        ok(cuptiActivityEnableDriverApi(cbid, 1));
    for (auto kind : {CUPTI_ACTIVITY_KIND_DEVICE, CUPTI_ACTIVITY_KIND_CONTEXT,
                      CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMCPY2})
        ok(cuptiActivityEnable(kind));
    anchor("start");
    if (fflush(out) || failures) return 0;
    return 1;
}
