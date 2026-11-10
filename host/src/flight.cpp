/*
 * The flight recorder: see ps2host/flight.h.
 */

#include "ps2host/flight.h"

#include "ps2host/host.h"
#include "ps2host/run.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>

namespace ps2host::flight {
namespace {

struct Recorder {
    std::FILE* file = nullptr;                  // PS2HOST_FLIGHT: every frame, to this file
    bool ring = false;                          // StartRing: the last frames, in memory
    std::string ring_path;
    std::size_t ring_frames = 0;
    std::deque<std::string> frames;             // the ring's frames that ended, oldest first
    std::size_t frames_bytes = 0;
    std::string current;                        // the ring's frame now
    std::uint64_t from = 0;
    bool started = false;                       // from frame `from` on
    std::map<u32, u64> last_counts;             // each function's calls at the last frame
    // The last K event, and how many more of the same came after it (a thread
    // that spins on a kernel call makes thousands a frame): one k line says so.
    std::uint32_t last_k_a = 0, last_k_b = 0;
    bool have_k = false;
    std::uint64_t k_repeats = 0;
    std::mutex lock;                            // events come from the GS thread too
};

// The ring's limit in memory, whatever its frame count: the oldest frames go first.
constexpr std::size_t kRingBytes = std::size_t(512) << 20;

Recorder& R() {
    static Recorder recorder;
    static const bool opened = [] {
        const char* path = std::getenv("PS2HOST_FLIGHT");
        if (!path) return false;
        recorder.file = std::fopen(path, "w");
        if (const char* from = std::getenv("PS2HOST_FLIGHT_FROM")) recorder.from = std::strtoull(from, nullptr, 10);
        if (recorder.file) std::setvbuf(recorder.file, nullptr, _IOFBF, 1 << 20);
        return recorder.file != nullptr;
    }();
    (void)opened;
    return recorder;
}

// One line, to the file or to the ring's frame now (the caller holds the lock
// when events may come from another thread).
void Line(Recorder& r, const char* format, ...) {
    char text[96];
    va_list args;
    va_start(args, format);
    const int n = std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    if (n <= 0) return;
    const std::size_t length = std::size_t(n) < sizeof text ? std::size_t(n) : sizeof text - 1;
    if (r.file) {
        std::fwrite(text, 1, length, r.file);
    } else {
        r.current.append(text, length);
    }
}

// The repeats of the last K event, said in one line (the caller holds the lock).
void FlushRepeats(Recorder& r) {
    if (r.k_repeats) {
        Line(r, "E %llu k %X %llX\n", (unsigned long long)ClockNs(), unsigned(r.last_k_a),
             (unsigned long long)r.k_repeats);
    }
    r.k_repeats = 0;
    r.have_k = false;
}

}  // namespace

bool On() {
    Recorder& r = R();
    return r.file != nullptr || r.ring;
}

void StartRing(const std::string& path, std::size_t frames) {
    Recorder& r = R();
    if (r.file || frames == 0) return;         // PS2HOST_FLIGHT records every frame already
    std::lock_guard<std::mutex> hold(r.lock);
    r.ring = true;
    r.ring_path = path;
    r.ring_frames = frames;
}

bool SaveRing(const std::string& path) {
    Recorder& r = R();
    if (!r.ring) return false;
    std::lock_guard<std::mutex> hold(r.lock);
    const std::string& target = path.empty() ? r.ring_path : path;
    std::FILE* out = std::fopen(target.c_str(), "wb");
    if (!out) return false;
    for (const std::string& frame : r.frames) std::fwrite(frame.data(), 1, frame.size(), out);
    std::fwrite(r.current.data(), 1, r.current.size(), out);
    std::fclose(out);
    std::fprintf(stderr, "[flight] the last %zu frames written to %s\n", r.frames.size() + 1, target.c_str());
    return true;
}

void Event(char kind, std::uint32_t a, std::uint32_t b) {
    Recorder& r = R();
    if ((!r.file && !r.ring) || !r.started) return;
    std::lock_guard<std::mutex> hold(r.lock);
    if (kind == 'K') {
        if (r.have_k && a == r.last_k_a && b == r.last_k_b) {
            ++r.k_repeats;
            return;
        }
        FlushRepeats(r);
        r.have_k = true;
        r.last_k_a = a;
        r.last_k_b = b;
    }
    Line(r, "E %llu %c %X %X\n", (unsigned long long)ClockNs(), kind, unsigned(a), unsigned(b));
}

void Frame(std::uint64_t frame) {
    Recorder& r = R();
    if (!r.file && !r.ring) return;
    const std::map<u32, u64>& counts = RunStats().calls;
    std::lock_guard<std::mutex> hold(r.lock);
    FlushRepeats(r);                            // a frame's repeats stay in that frame
    // Both maps in address order, walked together: the last counts updated in
    // place (a copy of the whole map each frame costs more than the lines).
    auto last = r.last_counts.begin();
    for (const auto& [function, count] : counts) {
        while (last != r.last_counts.end() && last->first < function) ++last;
        u64 earlier = 0;
        if (last != r.last_counts.end() && last->first == function) {
            earlier = last->second;
            last->second = count;
            ++last;
        } else {
            last = r.last_counts.emplace_hint(last, function, count);
            ++last;
        }
        // The calls of the frame that ended, by function.
        if (r.started && frame >= r.from && count != earlier)
            Line(r, "C %X %llu\n", unsigned(function), (unsigned long long)(count - earlier));
    }
    if (frame < r.from) return;                 // the counts before the first recorded frame
    r.started = true;
    if (r.ring) {
        // The frame that ended joins the ring; the oldest leave it.
        if (!r.current.empty()) {
            r.frames_bytes += r.current.size();
            r.frames.push_back(std::move(r.current));
            r.current = std::string();
        }
        while (!r.frames.empty() && (r.frames.size() > r.ring_frames || r.frames_bytes > kRingBytes)) {
            r.frames_bytes -= r.frames.front().size();
            r.frames.pop_front();
        }
    }
    Line(r, "F %llu %llu\n", (unsigned long long)frame, (unsigned long long)ClockNs());
    if (r.file) std::fflush(r.file);
}

}  // namespace ps2host::flight
