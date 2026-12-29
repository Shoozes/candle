// Private link for synthetic EVENT_RECORDs. No ETW entry points or graphics
// libraries. The controller, filter, callback, pipe and drain live in the
// same observer.obj used by the Windows link.
#include "trace_api.h"
#include <evntcons.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>

namespace {
using Tick = unsigned long long;
constexpr GUID provider = {0x802ec45a, 0x1e99, 0x4b83, {0x99, 0x20, 0x87, 0xc9, 0x82, 0x77, 0xba, 0x9d}};
constexpr USHORT ids[] = {27, 28, 29, 30, 31, 32, 110, 175, 176, 177, 178, 179, 180, 185, 250,
                          262, 263, 422, 423, 424, 431, 432, 433, 450, 451, 452};
constexpr wchar_t session[] = L"Candle-Qwen4-bbeaa7d15f9247dd99eef28b9a791788";
PEVENT_RECORD_CALLBACK deliver;
std::atomic<bool> stopped{false};
bool drained = false;
unsigned enables = 0, flushes = 0;
std::string mode;
FILE *data;
Tick epoch;

BOOL WINAPI counter(LARGE_INTEGER *value) {
    // Supplement start, trace start, ready, prefix, end, joined, sidecars.
    static unsigned i = 0;
    constexpr Tick ticks[] = {105, 110, 120, 600, 3850, 3900, 3910};
    if (i == 3 && !flushes)
        ++i; // Some controllers only request the final drain.
    if (i >= _countof(ticks))
        std::abort();
    value->QuadPart = ticks[i++] * 10000;
    return TRUE;
}
void WINAPI utc(FILETIME *time) {
    static unsigned i = 0;
    if (!i && (fopen_s(&data, "events.bin", "rb") || std::fread(&epoch, 8, 1, data) != 1))
        std::abort();
    const Tick value = epoch + (i++ ? 3900 : 110) * 10000;
    std::memcpy(time, &value, sizeof(value));
}
DWORD WINAPI pid() { return 57; }

ULONG WINAPI start(TRACEHANDLE *id, LPCWSTR name, PEVENT_TRACE_PROPERTIES props) {
    char line[64]{};
    if (!std::fgets(line, sizeof(line), data) || std::wcscmp(name, session) ||
        props->Wnode.ClientContext != 1 || !(props->LogFileMode & EVENT_TRACE_REAL_TIME_MODE))
        return ERROR_INVALID_DATA;
    mode.assign(line, std::strcspn(line, "\n"));
    *id = 13;
    return mode == "start" ? ERROR_INVALID_DATA : ERROR_SUCCESS;
}

TRACEHANDLE WINAPI open(PEVENT_TRACE_LOGFILEW file) {
    if (mode == "open" || std::wcscmp(file->LoggerName, session) ||
        file->ProcessTraceMode != (PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD |
                                  PROCESS_TRACE_MODE_RAW_TIMESTAMP) || !file->EventRecordCallback)
        return INVALID_PROCESSTRACE_HANDLE;
    deliver = file->EventRecordCallback;
    return 17;
}

ULONG WINAPI enable(TRACEHANDLE id, LPCGUID guid, ULONG action, UCHAR level, Tick any, Tick all,
                    ULONG timeout, PENABLE_TRACE_PARAMETERS params) {
    const auto expected = enables ? EVENT_CONTROL_CODE_CAPTURE_STATE : EVENT_CONTROL_CODE_ENABLE_PROVIDER;
    if (id != 13 || !IsEqualGUID(*guid, provider) || action != unsigned(expected) ||
        level != TRACE_LEVEL_VERBOSE || any != 0x4004843 || all || timeout != 3000 || !params ||
        params->Version != ENABLE_TRACE_PARAMETERS_VERSION_2 || params->FilterDescCount != 1 ||
        !params->EnableFilterDesc)
        return ERROR_INVALID_DATA;
    const auto &desc = params->EnableFilterDesc[0];
    const auto *filter = reinterpret_cast<const EVENT_FILTER_EVENT_ID *>(desc.Ptr);
    if (!filter || desc.Type != EVENT_FILTER_TYPE_EVENT_ID || desc.Size != 4 + sizeof(ids) ||
        filter->FilterIn != TRUE || filter->Reserved || filter->Count != _countof(ids) ||
        std::memcmp(filter->Events, ids, sizeof(ids)))
        return ERROR_INVALID_DATA;
    ++enables;
    return mode == (enables == 1 ? "enable" : "rundown") ? ERROR_INVALID_DATA : ERROR_SUCCESS;
}

bool batch() {
    struct Frame {
        USHORT id;
        UCHAR version, flags;
        Tick tick;
        USHORT length;
        UCHAR source, opcode;
    };
    static_assert(sizeof(Frame) == 24);
    unsigned size = 0;
    if (std::fread(&size, sizeof(size), 1, data) != 1 || size > 512)
        return false;
    for (unsigned i = 0; i < size; ++i) {
        BYTE bytes[1024];
        Frame frame{};
        if (std::fread(&frame, sizeof(frame), 1, data) != 1 || frame.length > sizeof(bytes) ||
            std::fread(bytes, 1, frame.length, data) != frame.length)
            return false;
        EVENT_RECORD r{};
        auto &head = r.EventHeader;
        head.ProviderId = frame.source == 1 ? EventTraceGuid : provider;
        if (frame.source == 2)
            head.ProviderId.Data1 ^= 1;
        head.EventDescriptor.Id = frame.id;
        head.EventDescriptor.Version = frame.version;
        head.EventDescriptor.Opcode = frame.opcode;
        head.TimeStamp.QuadPart = frame.tick;
        head.Flags = frame.flags;
        r.UserDataLength = frame.length;
        r.UserData = frame.source == 3 ? nullptr : bytes;
        deliver(&r);
    }
    return true;
}

ULONG WINAPI process(TRACEHANDLE *handles, ULONG count, LPFILETIME lo, LPFILETIME hi) {
    const auto deadline = GetTickCount64() + 3000;
    while (!stopped && GetTickCount64() < deadline)
        Sleep(1);
    if (!stopped || count != 1 || *handles != 17 || lo || hi)
        return ERROR_INVALID_DATA;
    // This batch can only be observed after STOP, before ProcessTrace returns.
    Sleep(5);
    drained = batch() && std::fgetc(data) == EOF && !std::ferror(data);
    std::fclose(data);
    return drained && mode != "process" ? ERROR_SUCCESS : ERROR_INVALID_DATA;
}

ULONG WINAPI control(TRACEHANDLE id, LPCWSTR name, PEVENT_TRACE_PROPERTIES p, ULONG action) {
    if (id != 13 || name || stopped)
        return ERROR_INVALID_DATA;
    if (action == EVENT_TRACE_CONTROL_FLUSH) {
        if (!flushes++ && !batch())
            return ERROR_INVALID_DATA;
        p->EventsLost = ((mode == "prefix_loss" && flushes == 1) ||
                         (mode == "flush_loss" && flushes == 2)) ? 1 : 0;
        return mode == "flush" && flushes == 2 ? ERROR_INVALID_DATA : ERROR_SUCCESS;
    }
    if (action != EVENT_TRACE_CONTROL_STOP)
        return ERROR_INVALID_DATA;
    p->EventsLost = mode == "events" ? 2 : 0;
    p->LogBuffersLost = mode == "buffers" ? 3 : 0;
    p->RealTimeBuffersLost = mode == "realtime" ? 5 : 0;
    p->BuffersWritten = mode == "empty" ? 0 : 2;
    stopped = true;
    return mode == "stop" ? ERROR_INVALID_DATA : ERROR_SUCCESS;
}

ULONG WINAPI close(TRACEHANDLE handle) {
    // The stop-error path closes the reader before joining its thread.
    if (handle != 17 || !stopped || mode == "close" || (mode != "stop" && !drained))
        return ERROR_INVALID_DATA;
    return ERROR_SUCCESS;
}
} // namespace

const TraceApi inputs{start, open, enable, process, control, close, counter, utc, pid};
