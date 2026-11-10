/*
 * The flight recorder: see ps2host/flight.h.
 */

#include "ps2host/flight.h"

#include "ps2host/host.h"
#include "ps2host/run.h"

#include <cstdio>
#include <cstdlib>
#include <map>

namespace ps2host::flight {
namespace {

struct Recorder {
    std::FILE* file = nullptr;
    std::uint64_t from = 0;
    bool started = false;                       // from frame `from` on
    std::map<u32, u64> last_counts;             // each function's calls at the last frame
};

Recorder& R() {
    static Recorder recorder = [] {
        Recorder r;
        const char* path = std::getenv("PS2HOST_FLIGHT");
        if (!path) return r;
        r.file = std::fopen(path, "w");
        if (const char* from = std::getenv("PS2HOST_FLIGHT_FROM")) r.from = std::strtoull(from, nullptr, 10);
        if (r.file) std::setvbuf(r.file, nullptr, _IOFBF, 1 << 20);
        return r;
    }();
    return recorder;
}

}  // namespace

bool On() { return R().file != nullptr; }

void Event(char kind, std::uint32_t a, std::uint32_t b) {
    Recorder& r = R();
    if (!r.file || !r.started) return;
    std::fprintf(r.file, "E %llu %c %X %X\n", (unsigned long long)ClockNs(), kind, unsigned(a), unsigned(b));
}

void Frame(std::uint64_t frame) {
    Recorder& r = R();
    if (!r.file) return;
    const std::map<u32, u64>& counts = RunStats().calls;
    if (frame < r.from) {
        r.last_counts = counts;                 // the counts before the first recorded frame
        return;
    }
    if (r.started) {
        // The calls of the frame that ended, by function.
        for (const auto& [function, count] : counts) {
            const auto before = r.last_counts.find(function);
            const u64 earlier = before == r.last_counts.end() ? 0 : before->second;
            if (count != earlier) std::fprintf(r.file, "C %X %llu\n", unsigned(function), (unsigned long long)(count - earlier));
        }
    }
    r.last_counts = counts;
    r.started = true;
    std::fprintf(r.file, "F %llu %llu\n", (unsigned long long)frame, (unsigned long long)ClockNs());
    std::fflush(r.file);
}

}  // namespace ps2host::flight
