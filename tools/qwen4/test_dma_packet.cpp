// Inert x64 fixture driver. No ETW, Windows graphics or CUDA entry points.
#include "dma_packet.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <io.h>

struct FixturePayload {
    unsigned char bytes[60];
    unsigned length;
    template <class T> T get(unsigned offset) const {
        if (offset + sizeof(T) > length)
            throw 1;
        T value;
        std::memcpy(&value, bytes + offset, sizeof(T));
        return value;
    }
    unsigned word(unsigned at) const { return get<unsigned>(at); }
    std::uint64_t wide(unsigned at) const { return get<std::uint64_t>(at); }
    unsigned alias(unsigned at) const {
        // The two synthetic handles share the same low 32 bits.
        auto handle = wide(at);
        if (handle == 0x100000001ULL)
            return 20;
        if (handle == 0x200000001ULL)
            return 30;
        throw 1;
    }
};

int main() {
    static_assert(sizeof(void *) == 8);
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        return 2;
    candle::DmaPackets writer(stdout, "bbeaa7d15f9247dd99eef28b9a791788", 57, 1050000, 0x4004843);
    std::uint64_t header[5];
    for (;;) {
        if (std::fread(header, sizeof(header), 1, stdin) != 1)
            return 2;
        auto [ordinal, id, version, tick, size] = header;
        if (!id)
            return writer.finish(tick, ordinal, version, size) ? 0 : 1;
        FixturePayload payload{};
        if (size > sizeof(payload.bytes) || id > 65535 || version > 255 ||
            std::fread(payload.bytes, 1, size, stdin) != size)
            return 2;
        payload.length = static_cast<unsigned>(size);
        writer.packet(ordinal, static_cast<unsigned>(id), static_cast<unsigned>(version), tick, payload);
    }
}
