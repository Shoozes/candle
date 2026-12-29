// Packet projection for the offline CUDA copy diagnostic. The caller owns
// the stream and supplies the primary observer's payload and alias table.
#pragma once

#include <cstdio>
#include <cstring>

namespace candle {
class DmaPackets {
    using Tick = unsigned long long;
    FILE *file;
    Tick rows = 0, malformed = 0, next = 0;
    bool closed = false;

public:
    DmaPackets(FILE *stream, const char *nonce, unsigned pid, Tick start, Tick mask) : file(stream) {
        if (!file || !nonce || std::strlen(nonce) != 32 ||
            std::strspn(nonce, "0123456789abcdef") != 32 || !pid || !start || mask != 0x4004843 ||
            std::fprintf(file, "[\"start\",\"%s\",%u,%llu,%llu,\"dxg-dma-x64-v1\",[175,176,177,178,179,180]]\n",
                         nonce, pid, start, mask) < 0)
            throw 1;
    }

    // Invoke before the primary ordinal advances. Only 175/176 also enter
    // the main trace. 178..180 continue into the queue supplement.
    template <class Payload>
    bool packet(Tick ordinal, unsigned id, unsigned version, Tick qpc, const Payload &p) noexcept {
        constexpr unsigned versions[] = {1, 0, 1, 1, 0, 1};
        constexpr unsigned sizes[] = {44, 28, 52, 60, 16, 32};
        try {
            if (closed || rows >= 2000000 || ordinal < next || id < 175 || id > 180 ||
                version != versions[id - 175] || p.length != sizes[id - 175])
                throw 1;
            auto context = p.alias(0);
            if (!context || context > 65537)
                throw 1;
            Tick row[10] = {ordinal, id, qpc, context};
            row[4] = p.word(id == 175 ? 16 : 8);
            row[5] = p.word(id == 175 ? 28 : id <= 177 ? 20 : 12);
            unsigned count = 6;
            if (id == 175) {
                row[count++] = p.wide(20);
                row[count++] = p.alias(8);
                if (!row[7] || row[7] > 65537)
                    throw 1;
                row[count++] = p.word(40);
            } else if (id == 176 || id == 177) {
                row[count++] = p.wide(12);
                row[count++] = p.word(24);
                if (id == 177) {
                    row[count++] = p.word(28);
                    // Only retain whether any fault details were present.
                    row[count++] = p.wide(32) || p.word(40) || p.wide(44);
                }
            } else if (id == 178) {
                row[count++] = p.wide(52);
            } else if (id == 180) {
                row[count++] = p.word(16);
                row[count++] = p.word(20);
            }
            for (unsigned i = 0; i < count; ++i)
                if (std::fprintf(file, "%c%llu", i ? ',' : '[', row[i]) < 0)
                    throw 1;
            if (std::fputs("]\n", file) < 0)
                throw 1;
            next = ordinal + (id == 175 || id == 176);
            ++rows;
            return true;
        } catch (...) {
            ++malformed;
            return false;
        }
    }

    bool finish(Tick end, Tick events, Tick records, Tick lost) {
        if (closed)
            return false;
        closed = true;
        // A rejected primary callback can leave fewer rows than events.
        // Retain that failed drain as evidence instead of omitting its footer.
        if (events < next || records < events)
            ++malformed;
        return std::fprintf(file, "[\"end\",%llu,%llu,%llu,%llu,%llu,%llu]\n",
                            end, events, records, rows, malformed, lost) >= 0 &&
               std::fflush(file) == 0 && !std::ferror(file) && !malformed && !lost;
    }
};
} // namespace candle
