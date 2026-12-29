// Extended observer only. Both sidecars use the primary Payload's handle map
// and are serialized by the same callback lock. No raw addresses are written.
#pragma once

#include "dma_packet.h"
#include <optional>
#include <share.h>
#include <string>

namespace candle {
class DmaObserver {
    using Tick = unsigned long long;
    FILE *extra = nullptr, *packet = nullptr;
    std::optional<DmaPackets> dma;
    Tick additions = 0;
    Tick malformed = 0;

    static bool flush(FILE *file) {
        return std::fflush(file) == 0 && !std::ferror(file);
    }

    static bool close(FILE *&file) {
        if (!file)
            return true;
        const bool ok = std::fclose(file) == 0;
        file = nullptr;
        return ok;
    }

public:
    DmaObserver() = default;
    DmaObserver(const DmaObserver &) = delete;
    DmaObserver &operator=(const DmaObserver &) = delete;
    ~DmaObserver() {
        close(packet);
        close(extra);
    }

    // The existing controller redirects stdout to a new dxg.jsonl. Derive
    // siblings from that handle, never from the working directory or nonce.
    bool open(const wchar_t *nonce, unsigned pid, Tick start, Tick mask) noexcept {
        try {
            const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
            std::wstring path(32768, L'\0');
            const DWORD n = GetFinalPathNameByHandleW(output, path.data(), DWORD(path.size()), 0);
            if (!n || n >= path.size() || GetFileType(output) != FILE_TYPE_DISK)
                return false;
            path.resize(n);
            const auto pos = path.rfind(L'\\');
            if (pos == path.npos || path.substr(pos + 1) != L"dxg.jsonl")
                return false;
            path.resize(pos + 1);
            const auto supplement = path + L"supplement.jsonl", projection = path + L"dma.jsonl";
            if (GetFileAttributesW(supplement.c_str()) != INVALID_FILE_ATTRIBUTES ||
                GetFileAttributesW(projection.c_str()) != INVALID_FILE_ATTRIBUTES)
                return false;
            // Exclusive creation, read-only inspection of a flushed prefix.
            extra = _wfsopen(supplement.c_str(), L"wbx", _SH_DENYWR);
            if (!extra)
                return false;
            packet = _wfsopen(projection.c_str(), L"wbx", _SH_DENYWR);
            if (!packet)
                return false;
            char tag[33]{};
            for (unsigned i = 0; i < 32; ++i)
                tag[i] = char(nonce[i]); // already validated as lowercase hex
            dma.emplace(packet, tag, pid, start, mask);
            return std::fprintf(extra, "[\"start\",\"%s\",%u,%llu,%llu]\n", tag, pid, start, mask) >= 0 &&
                   checkpoint();
        } catch (...) {
            return false;
        }
    }

    // Return true for sidecar-only events. The ordinal counts original
    // callbacks, excluding the inner entries of a scheduling log (432).
    template <class Payload>
    bool collect(Tick ordinal, unsigned id, unsigned version, Tick qpc, const Payload &p) {
        if (id >= 175 && id <= 180) {
            if (!dma->packet(ordinal, id, version, qpc, p))
                throw 1;
            if (id <= 177)
                return id == 177; // 175/176 also go to the main stream
        }
        try {
            if (additions >= 2000000)
                throw 1;
            int written;
            switch (id) {
            case 178:
            case 179:
            case 180: // ABI already checked by DmaPackets
                written = std::fprintf(extra, "[%llu,%u,%llu,%u,%u,%u,%llu]\n", ordinal, id, qpc,
                                       p.alias(0), p.word(8), p.word(12), id == 178 ? p.wide(52) : 0ULL);
                break;
            case 185: {
                const unsigned n = p.word(20);
                if (version || n > (65535 - 24) / 8 || p.length != 24 + n * 8)
                    throw 1;
                written = std::fprintf(extra, "[%llu,185,%llu,%u,%llu,%u,%u,%llu,%llu]\n", ordinal,
                                       qpc, p.alias(0), p.wide(8), p.word(16), n, n ? p.wide(24) : 0ULL,
                                       n ? p.wide(24 + 8 * (n - 1)) : 0ULL);
                break;
            }
            case 262:
            case 431:
                if (version || p.length != (id == 431 ? 44 : 40))
                    throw 1;
                written = std::fprintf(extra, "[%llu,%u,%llu,%u,%u,%u,%llu,%llu,%llu,%u]\n",
                                       ordinal, id, qpc, p.alias(0), p.word(8), p.word(12),
                                       p.wide(16), p.wide(24), p.wide(32), id == 431 ? p.word(40) : 0U);
                break;
            case 263: {
                const unsigned bits = p.word(16), size = p.word(20);
                if (version || size > 65535 - 24 || p.length != 24 + size)
                    throw 1;
                const unsigned stride = bits == 32 ? 4 : (bits > 32 && bits <= 64 ? 8 : 0);
                const bool pair = stride && size >= 2 * stride && size % stride == 0;
                Tick first = 0, second = 0;
                if (pair) {
                    first = stride == 4 ? p.word(24) : p.wide(24);
                    second = stride == 4 ? p.word(28) : p.wide(32);
                }
                written = std::fprintf(extra, "[%llu,263,%llu,%u,%u,%u,%u,%u,%u,%llu,%llu]\n",
                                       ordinal, qpc, p.alias(0), p.word(8), p.word(12), bits, size,
                                       unsigned(pair), first, second);
                break;
            }
            case 452:
                if (version || p.length != 12)
                    throw 1;
                written = std::fprintf(extra, "[%llu,452,%llu,%u,%u]\n", ordinal, qpc,
                                       p.alias(0), p.word(8));
                break;
            default:
                return false;
            }
            if (written < 0)
                throw 1;
            ++additions;
            return true;
        } catch (...) {
            ++malformed;
            throw;
        }
    }

    bool checkpoint() const {
        return !malformed && flush(extra) && flush(packet);
    }

    // These are cumulative session counters. ControlTrace may overwrite
    // them on subsequent calls, so keep each high-water mark exactly once.
    static void preserve(EVENT_TRACE_PROPERTIES &now, const EVENT_TRACE_PROPERTIES &prior) {
        if (now.EventsLost < prior.EventsLost)
            now.EventsLost = prior.EventsLost;
        if (now.LogBuffersLost < prior.LogBuffersLost)
            now.LogBuffersLost = prior.LogBuffersLost;
        if (now.RealTimeBuffersLost < prior.RealTimeBuffersLost)
            now.RealTimeBuffersLost = prior.RealTimeBuffersLost;
    }

    bool finish(Tick end, Tick events, Tick records, Tick lost) {
        // Only after STOP, ProcessTrace return and join. Attempt both footers
        // and both closes even when the observer must refuse the result.
        const bool packets = dma->finish(end, events, records, lost);
        const bool written = std::fprintf(extra, "[\"end\",%llu,%llu,%llu,%llu,%llu,%llu]\n",
                                          end, events, records, additions, malformed, lost) >= 0 &&
                             flush(extra);
        const bool packet_closed = close(packet);
        const bool extra_closed = close(extra);
        return written && packet_closed && extra_closed && packets && !malformed && !lost;
    }
};
} // namespace candle
