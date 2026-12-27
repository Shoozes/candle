// Filtered, locally owned DxgKrnl observer for the Windows Qwen4 timing check.
// No ETL or global kernel logger. Stop only our handle, then drain ProcessTrace.
// Build with the x64 MSVC environment and advapi32.lib.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <initguid.h>
#include <evntrace.h>
#include <evntcons.h>
#include <evntprov.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace {
using U64 = unsigned long long;
const GUID dxg = {0x802ec45a, 0x1e99, 0x4b83, {0x99, 0x20, 0x87, 0xc9, 0x82, 0x77, 0xba, 0x9d}};
constexpr auto keywords = 0x4000843ULL;
struct Properties {
    EVENT_TRACE_PROPERTIES props;
    WCHAR name[128];
};
U64 tick() {
    LARGE_INTEGER stamp;
    QueryPerformanceCounter(&stamp);
    return stamp.QuadPart;
}
U64 stamp() {
    FILETIME t;
    GetSystemTimePreciseAsFileTime(&t);
    return (U64(t.dwHighDateTime) << 32) | t.dwLowDateTime;
}
// User data is packed, even on x64. Retain only local ordinal aliases for
// kernel object handles. Never write addresses, buffers or command payloads.
struct Payload {
    const BYTE *bytes;
    USHORT length;
    template <typename T> T get(size_t offset) const {
        T value;
        if (offset + sizeof(T) > length)
            throw 1;
        memcpy(&value, bytes + offset, sizeof(T));
        return value;
    }
    unsigned word(size_t offset) const { return get<unsigned>(offset); }
    U64 wide(size_t offset) const { return get<U64>(offset); }
    unsigned alias(size_t offset) const {
        static std::map<U64, unsigned> tokens;
        U64 key = wide(offset);
        if (!key)
            return 0;
        if (tokens.size() > 65536)
            throw 1;
        return tokens.emplace(key, unsigned(tokens.size()) + 1).first->second;
    }
};
U64 lost = 0, events = 0, records = 0;
std::mutex stream;
void WINAPI consume(PEVENT_RECORD event) {
    std::lock_guard<std::mutex> guard(stream);
    const auto &head = event->EventHeader;
    if (!IsEqualGUID(head.ProviderId, dxg)) {
        if (IsEqualGUID(head.ProviderId, EventTraceGuid) &&
            head.EventDescriptor.Opcode == EVENT_TRACE_TYPE_INFO)
            return;
        ++lost;
        return;
    }
    auto id = head.EventDescriptor.Id;
    auto version = head.EventDescriptor.Version;
    const Payload p{static_cast<const BYTE *>(event->UserData), event->UserDataLength};
    auto qpc = head.TimeStamp.QuadPart;
    ++events;
    if (records >= 2000000) {
        ++lost;
        return;
    }
    try {
        if (head.Flags & EVENT_HEADER_FLAG_32_BIT_HEADER)
            throw 1;
        switch (id) {
        case 110: // adapter, PCI vendor, LUID
            if (version != 1 || p.length != p.word(8) + 56)
                throw 1;
            printf("[%u,%lld,%u,%u,%llu]\n", id, qpc, p.alias(0), p.word(28 + p.word(8)),
                   p.wide(p.length - 8));
            break;
        case 27:
        case 28:
        case 29: // device, adapter, PID
            if (version != 2 || p.length != 60)
                throw 1;
            printf("[%u,%lld,%u,%u,%llu]\n", id, qpc, p.alias(20), p.alias(8), p.wide(0));
            break;
        case 30:
        case 31:
        case 32: // context, device, node
            if (version != 0 || p.length != 64)
                throw 1;
            printf("[%u,%lld,%u,%u,%u]\n", id, qpc, p.alias(40), p.alias(0), p.word(8));
            break;
        case 422:
        case 423:
        case 424: // queue, context, parent
            if (version != 0 || p.length != 24)
                throw 1;
            printf("[%u,%lld,%u,%u,%u]\n", id, qpc, p.alias(8), p.alias(0), p.alias(16));
            break;
        case 433: // context, scheduler object, KMD context, OS handle
            if (version != 1 || p.length != 32)
                throw 1;
            printf("[%u,%lld,%u,%u,%u,%u]\n", id, qpc, p.alias(0), p.alias(8), p.alias(16),
                   p.alias(24));
            break;
        case 250:
            if (version != 0 || p.length < 18)
                throw 1;
            printf("[%u,%lld,%u,%u,%u]\n", id, qpc, p.alias(0), p.word(8), p.word(12));
            break;
        case 175:
        case 176: // DMA boundaries, separate from scheduling log
            if (version != (id == 175) || p.length != (id == 175 ? 44 : 28))
                throw 1;
            printf("[%u,%lld,%u,%llu]\n", id, qpc, p.alias(0), p.wide(id == 175 ? 20 : 12));
            break;
        case 450:
        case 451: // hardware queue work; cannot establish runtime alone
            if (version != 0 || p.length != (id == 450 ? 32 : 16))
                throw 1;
            printf("[%u,%lld,%u,%llu]\n", id, qpc, p.alias(0), p.wide(8));
            break;
        case 432: { // DXGK_SCHEDULING_LOG_ENTRY on the qualified local ABI
            unsigned bytes = p.word(48);
            if (version != 0 || bytes != unsigned(p.length - 52) || !bytes || bytes % 32)
                throw 1;
            printf("[%u,%lld,%u,%u,%u,%llu,%llu,%llu,%llu,%u]\n", id, qpc, p.alias(0), p.word(8),
                   p.word(12), p.wide(16), p.wide(24), p.wide(32), p.wide(40), bytes / 32);
            for (unsigned at = 52; at < p.length; at += 32) {
                if (p.wide(at + 8) != 0 || p.word(at + 24) > 3)
                    throw 1;
                printf("[0,%llu,%u,%u]\n", p.wide(at), p.alias(at + 16), p.word(at + 24));
                ++records;
            }
            break;
        }
        default:
            throw 1;
        }
        ++records;
    } catch (...) {
        ++lost;
    }
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    static_assert(sizeof(void *) == 8);
    if (argc != 2 || wcslen(argv[1]) != 32 || wcsspn(argv[1], L"0123456789abcdef") != 32)
        return 2;
    WCHAR name[128];
    swprintf_s(name, L"Candle-Qwen4-%ls", argv[1]);
    HANDLE control = GetStdHandle(STD_INPUT_HANDLE);
    if (GetFileType(control) != FILE_TYPE_PIPE)
        return 2;
    Properties storage = {};
    auto &p = storage.props;
    p.Wnode.BufferSize = sizeof(storage);
    p.Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    p.Wnode.ClientContext = 1;
    p.LoggerNameOffset = sizeof(p);
    p.BufferSize = 64;
    p.MinimumBuffers = 16;
    p.MaximumBuffers = 128;
    p.LogFileMode = EVENT_TRACE_REAL_TIME_MODE | EVENT_TRACE_NO_PER_PROCESSOR_BUFFERING;
    p.FlushTimer = 1;
    LARGE_INTEGER hz;
    QueryPerformanceFrequency(&hz);
    printf("[\"start\",\"%ls\",%lu,%llu,%llu,%lld]\n", argv[1], GetCurrentProcessId(), tick(),
           stamp(), hz.QuadPart);
    fflush(stdout);
    TRACEHANDLE log = 0;
    auto start = StartTraceW(&log, name, &p);
    if (start != ERROR_SUCCESS) {
        fprintf(stderr, "StartTrace %lu\n", start);
        return 3;
    }
    EVENT_TRACE_LOGFILEW file = {};
    file.LoggerName = name;
    file.ProcessTraceMode = PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD |
                            PROCESS_TRACE_MODE_RAW_TIMESTAMP;
    file.EventRecordCallback = consume;
    auto reader = OpenTraceW(&file);
    if (reader == INVALID_PROCESSTRACE_HANDLE) {
        fprintf(stderr, "OpenTrace %lu\n", GetLastError());
        ControlTraceW(log, nullptr, &p, EVENT_TRACE_CONTROL_STOP);
        return 4;
    }
    ULONG processed = ERROR_INVALID_HANDLE;
    std::thread thread;
    try {
        thread = std::thread([&] { processed = ProcessTrace(&reader, 1, nullptr, nullptr); });
    } catch (...) {
        ControlTraceW(log, nullptr, &p, EVENT_TRACE_CONTROL_STOP);
        CloseTrace(reader);
        return 5;
    }
    struct Filter {
        BOOLEAN include;
        UCHAR reserved;
        USHORT count;
        USHORT events[17];
    };
    Filter ids = {TRUE,
                  0,
                  17,
                  {27, 28, 29, 30, 31, 32, 110, 175, 176, 250, 422, 423, 424, 432, 433, 450, 451}};
    EVENT_FILTER_DESCRIPTOR desc = {(ULONGLONG)&ids, sizeof(ids), EVENT_FILTER_TYPE_EVENT_ID};
    ENABLE_TRACE_PARAMETERS params = {};
    params.Version = ENABLE_TRACE_PARAMETERS_VERSION_2;
    params.EnableFilterDesc = &desc;
    params.FilterDescCount = 1;
    auto enable = EnableTraceEx2(log, &dxg, EVENT_CONTROL_CODE_ENABLE_PROVIDER, TRACE_LEVEL_VERBOSE,
                                 keywords, 0, 3000, &params);
    auto rundown = enable ? enable
                          : EnableTraceEx2(log, &dxg, EVENT_CONTROL_CODE_CAPTURE_STATE,
                                           TRACE_LEVEL_VERBOSE, keywords, 0, 3000, &params);
    auto ready = tick();
    bool finished = false;
    if (!rundown) {
        fprintf(stderr, "ready %llu\n", ready);
        fflush(stderr);
        // Covers the existing 240-second admission, 3600-second Job and release.
        auto until = GetTickCount64() + 3900000;
        DWORD bytes;
        while (GetTickCount64() < until &&
               PeekNamedPipe(control, nullptr, 0, nullptr, &bytes, nullptr)) {
            if (bytes) {
                char c;
                if (!ReadFile(control, &c, 1, &bytes, nullptr) || bytes != 1)
                    break;
                if (c == 'P') {
                    // Inspect the committed prefix before dispatch. Only STOP
                    // plus ProcessTrace below can seal the complete stream.
                    auto status = ControlTraceW(log, nullptr, &p, EVENT_TRACE_CONTROL_FLUSH);
                    std::lock_guard<std::mutex> guard(stream);
                    if (status || fflush(stdout) || ferror(stdout))
                        break;
                    fprintf(stderr, "prefix %llu %llu %llu %llu %lu %lu %lu\n", tick(), events,
                            records, lost, p.EventsLost, p.LogBuffersLost, p.RealTimeBuffersLost);
                    fflush(stderr);
                    continue;
                }
                finished = (c == 'X');
                break;
            }
            Sleep(20);
        }
    }
    auto end = tick();
    auto flush = ControlTraceW(log, nullptr, &p, EVENT_TRACE_CONTROL_FLUSH);
    auto stop = ControlTraceW(log, nullptr, &p, EVENT_TRACE_CONTROL_STOP);
    if (stop)
        CloseTrace(reader);
    thread.join();
    auto closed = stop ? stop : CloseTrace(reader);
    printf(
        "[\"end\",%llu,%llu,%llu,%llu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%llu,%llu,%llu,%lu,%d]\n",
        ready, end, tick(), stamp(), enable, rundown, flush, stop, processed, closed, p.EventsLost,
        p.LogBuffersLost, p.RealTimeBuffersLost, lost, events, records, p.BuffersWritten,
        int(finished));
    bool ok = finished && !(enable || rundown || flush || stop || processed || closed ||
                            p.EventsLost || p.LogBuffersLost || p.RealTimeBuffersLost || lost ||
                            !events || !records || ferror(stdout));
    return ok && fflush(stdout) == 0 ? 0 : 6;
}
