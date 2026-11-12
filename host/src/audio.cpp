/*
 * The port's sound (--audio): the SPU2's mixed output (spu2.cpp) played through
 * the system's audio engine (WASAPI, shared mode), or its wave device (waveOut)
 * where that cannot open.
 *
 * The SPU2 produces samples as the IOP runs, in bursts (a frame's worth, or a
 * half-buffer's), by the emulated clock; the device takes them at its own,
 * steadily. Between the two is a ring: AudioFrames puts the samples in, an
 * audio thread takes them out as the device asks. The ring is kept near a
 * target fill (kTargetMs: enough to ride out a burst and a late frame) by
 * playing it a little faster or slower than it came - at most half a percent,
 * a pitch no one hears - so neither a clock's drift nor a hitch builds into
 * lag: the old queue only ever grew after each hitch, until every buffer was
 * full and samples were dropped (crackling, and a picture 170 ms ahead of its
 * sound). An empty ring plays silence, faded out over a few samples rather
 * than cut off, and fills to the target again before it plays on.
 *
 * --audio-wav records the SPU2's output itself to a WAV file, instead of (or as
 * well as) playing it: how sound is checked without anyone listening
 * (tools/audiocheck.py).
 *
 * PS2HOST_AUDIO_LOG=1: every two seconds, how the sound came and went.
 * PS2HOST_AUDIO_MUTE=1: played (the device measured) but silent.
 * PS2HOST_AUDIO_LATENCY_MS=n: the ring's target, 20 to 250 ms.
 * PS2HOST_AUDIO_WAVEOUT=1: the wave device even where WASAPI would open.
 * PS2HOST_AUDIO_OUT_RAW=file: what the device is given, raw stereo float32.
 * PS2HOST_AUDIO_STRETCH=r: up to r slower than real time (the recorder:
 *   0.15), time-stretched - the pitch kept - when r is past 0.5%.
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <mmreg.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#undef small            // rpcndr.h's, through the COM headers; run.h names a parameter so

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ps2host/music.h"
#include "ps2host/run.h"
#include "ps2host/timeline.h"

#pragma comment(lib, "winmm.lib")
#pragma comment(lib, "ole32.lib")

namespace ps2host {

namespace {

constexpr int kRate = 48000;
constexpr unsigned kRingFrames = 1u << 15;      // 683 ms: room for a long hitch's catch-up
constexpr double kMaxStretch = 0.005;           // the rate control's reach: +-0.5%
constexpr unsigned kFadeFrames = 96;            // 2 ms: into and out of silence

// The ring between the SPU2 (one writer) and the audio thread (one reader):
// interleaved stereo floats; positions count frames and only ever grow.
struct Ring {
    std::vector<float> data = std::vector<float>(kRingFrames * 2);
    std::atomic<unsigned long long> written{0}, read{0};
    unsigned long long Filled() const { return written.load(std::memory_order_acquire) - read.load(std::memory_order_acquire); }
};

struct Stats {
    std::atomic<unsigned> batches{0}, ran_dry{0};
    std::atomic<unsigned long long> dropped{0};
    std::atomic<double> longest_ms{0};
    std::atomic<int> fewest_ms{1 << 30}, most_ms{0};
    std::atomic<double> stretch_min{1}, stretch_max{1};
};

struct Device {
    Ring ring;
    Stats stats;
    unsigned target_frames = kRate * 60 / 1000;
    double slow_reach = kMaxStretch;    // how much slower than the device it may play (Render)
    bool mute = false;
    bool log = false;
    std::atomic<bool> open{false}, stop{false};
    std::atomic<int> opened{0};         // the audio thread's answer: 1 a device, -1 none
    std::thread thread;
    std::FILE* wav = nullptr;
    unsigned long long wav_frames = 0;
    std::chrono::steady_clock::time_point last_batch{};

    // The reader's state (the audio thread's alone).
    double phase = 0;                   // between the frame `read` and the next, 0-1
    double smoothed_fill = 0;           // the ring's fill, averaged over ~100 ms
    bool buffering = true;              // filling to the target before playing on
    float last[2] = {0, 0};             // the last frame played: faded out from
    unsigned fade = 0;                  // frames left of a fade in

    // Time-stretch (the recorder: PS2HOST_AUDIO_STRETCH): a game slower than
    // real time plays its sound slower at the same pitch, as PCSX2's
    // SoundTouch does - WSOLA: 21 ms grains, half overlapped (Hann windows,
    // which sum to 1), each started where it best continues the one before
    // within +-5 ms of where the tempo puts it. At tempo 1 the best match
    // is the sound's own continuation: played as it came.
    static constexpr unsigned kHop = 512;           // 10.7 ms
    static constexpr unsigned kSearch = 256;        // 5.3 ms each way
    bool stretch = false;
    float window[2 * kHop] = {};
    float hop_out[2 * kHop] = {};                   // one hop played out (stereo)
    unsigned hop_at = kHop;                         // frames of it played (kHop: none left)
    float tail[2 * kHop] = {};                      // the last grain's second half, windowed
    double grain_ideal = 0;                         // where the tempo puts the next grain
    unsigned long long grain_last = 0;              // the last grain's start
    bool primed = false;                            // a grain played since the last silence
    bool StretchHop(double tempo);

    ~Device() { Close(); }
    void Close() {
        stop = true;
        if (thread.joinable()) thread.join();
        open = false;
        if (!wav) return;
        WriteHeader(unsigned(wav_frames * 4));
        std::fclose(wav);
        wav = nullptr;
    }
    void WriteHeader(unsigned data) {
        unsigned char h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ',
                               16, 0, 0, 0, 1, 0, 2, 0, 0x80, 0xBB, 0, 0, 0, 0xEE, 2, 0,
                               4, 0, 16, 0, 'd', 'a', 't', 'a', 0, 0, 0, 0};
        const unsigned riff = 36 + data;
        std::memcpy(h + 4, &riff, 4);
        std::memcpy(h + 40, &data, 4);
        std::fseek(wav, 0, SEEK_SET);
        std::fwrite(h, 1, 44, wav);
        std::fseek(wav, 0, SEEK_END);
    }

    // `frames` stereo frames for the device, taken from the ring at the
    // controlled rate. Called by the audio thread only.
    void Render(float* out, unsigned frames);
};

Device& D() {
    static Device device;
    return device;
}

template <typename T>
void AtomicMax(std::atomic<T>& a, T v) {
    T now = a.load();
    while (v > now && !a.compare_exchange_weak(now, v)) {
    }
}
template <typename T>
void AtomicMin(std::atomic<T>& a, T v) {
    T now = a.load();
    while (v < now && !a.compare_exchange_weak(now, v)) {
    }
}

// Catmull-Rom through four frames, at t (0-1) between the middle two.
inline float Cubic(float a, float b, float c, float d, float t) {
    return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d + t * (3.0f * (b - c) + d - a)));
}

// One hop of time-stretched sound into hop_out; false if the ring has too
// little for the next grain (the caller plays silence and buffers).
bool Device::StretchHop(double tempo) {
    const float* data = ring.data.data();
    auto at = [&](unsigned long long n, int ch) { return data[2 * (n % kRingFrames) + ch]; };
    const unsigned long long end = ring.written.load(std::memory_order_acquire);
    const unsigned long long oldest = ring.read.load(std::memory_order_relaxed);
    unsigned long long start = 0;
    if (!primed) {
        start = oldest;
        if (start + 2 * kHop > end) return false;
        grain_ideal = double(start);
        std::fill(std::begin(tail), std::end(tail), 0.0f);
    } else {
        const unsigned long long ideal = (unsigned long long)grain_ideal;
        const unsigned long long low = std::max(oldest, ideal > kSearch ? ideal - kSearch : 0ull);
        const unsigned long long high = ideal + kSearch;
        if (high + 2 * kHop > end) return false;
        // The candidate whose start sounds most like the last grain's own
        // continuation (every 4th frame, both channels summed; normalised).
        const unsigned long long natural = grain_last + kHop;
        double best_score = -1e30;
        start = ideal;
        for (unsigned long long s = low; s <= high; ++s) {
            double dot = 0, energy = 1e-9;
            for (unsigned i = 0; i < kHop; i += 4) {
                const double want = double(at(natural + i, 0)) + double(at(natural + i, 1));
                const double have = double(at(s + i, 0)) + double(at(s + i, 1));
                dot += want * have;
                energy += have * have;
            }
            const double score = dot / std::sqrt(energy);
            if (score > best_score) {
                best_score = score;
                start = s;
            }
        }
    }
    // The grain: its first half overlaps the last grain's second half.
    for (unsigned i = 0; i < kHop; ++i) {
        for (int ch = 0; ch < 2; ++ch) {
            const float first = at(start + i, ch) * window[i];
            const float second = at(start + kHop + i, ch) * window[kHop + i];
            hop_out[2 * i + ch] = tail[2 * i + ch] + first;
            tail[2 * i + ch] = second;
        }
    }
    grain_last = start;
    grain_ideal += double(kHop) * tempo;
    primed = true;
    // Kept from here on: what the next search and grain may read.
    const double next_low = grain_ideal - double(kSearch);
    unsigned long long keep = std::min(grain_last + kHop, next_low > 0 ? (unsigned long long)next_low : 0ull);
    keep = std::max(keep, oldest);
    ring.read.store(keep, std::memory_order_release);
    return true;
}

void Device::Render(float* out, unsigned frames) {
    const unsigned long long available = ring.Filled();
    // The fill the rate control steers by: the ring's, smoothed - it jumps by a
    // whole batch each time the SPU2 delivers one.
    smoothed_fill += (double(available) - smoothed_fill) * 0.05;
    if (buffering) {
        if (available < target_frames) {
            std::fill(out, out + 2 * frames, 0.0f);
            return;
        }
        buffering = false;
        fade = kFadeFrames;
        smoothed_fill = double(available);
    }
    // Far fuller than the target (a burst after a hitch, a load, a movie): the
    // rate control's 0.5% would take minutes to play it down, and every sound
    // would be that late until then - a menu's click 600 ms after the press.
    // Skip ahead to the target instead, faded in from there.
    const unsigned long long ceiling = 3ull * target_frames;
    if (available > ceiling) {
        const unsigned long long newest = ring.written.load(std::memory_order_acquire);
        ring.read.store(newest - target_frames, std::memory_order_release);
        smoothed_fill = double(target_frames);
        phase = 0;
        primed = false;                 // the time-stretch starts again from here
        hop_at = kHop;
        fade = kFadeFrames;
        if (log) stats.dropped += available - target_frames;
    }
    // Faster when fuller than the target, slower when emptier: the step, in
    // ring frames per device frame.
    const double error = (smoothed_fill - double(target_frames)) / double(target_frames);
    // Emptier than the target: slower by up to slow_reach (PS2HOST_AUDIO_STRETCH;
    // 0.5% unless set) - a game slower than the clock for a while (virtual
    // time paced, its heaviest frames late) plays a little low rather than
    // in pieces, the ring run dry and refilled again and again.
    const double reach = error < 0.0 ? slow_reach : kMaxStretch;
    const double step = 1.0 + std::clamp(error * reach * 2.0, -reach, kMaxStretch);
    if (log) {
        AtomicMin(stats.stretch_min, step);
        AtomicMax(stats.stretch_max, step);
    }
    unsigned k = 0;
    if (stretch) {
        // Time-stretched: the tempo is the step, the pitch kept.
        for (; k < frames; ++k) {
            if (hop_at == kHop) {
                if (!StretchHop(step)) break;
                hop_at = 0;
            }
            for (int ch = 0; ch < 2; ++ch) {
                float v = hop_out[2 * hop_at + ch];
                if (fade) v *= float(kFadeFrames - fade) / float(kFadeFrames);
                out[2 * k + ch] = v;
            }
            if (fade) --fade;
            last[0] = out[2 * k];
            last[1] = out[2 * k + 1];
            ++hop_at;
        }
        if (k < frames) {
            primed = false;
            hop_at = kHop;
        }
    }
    const float* data = ring.data.data();
    unsigned long long at = ring.read.load(std::memory_order_relaxed);
    const unsigned long long end = ring.written.load(std::memory_order_acquire);
    auto frame = [&](unsigned long long n, int ch) { return data[2 * (n % kRingFrames) + ch]; };
    for (; !stretch && k < frames; ++k) {
        // Four frames around the position: at-1, at, at+1, at+2.
        if (at + 2 >= end) break;
        const float t = float(phase);
        for (int ch = 0; ch < 2; ++ch) {
            const float before = at ? frame(at - 1, ch) : frame(at, ch);
            float v = Cubic(before, frame(at, ch), frame(at + 1, ch), frame(at + 2, ch), t);
            if (fade) v *= float(kFadeFrames - fade) / float(kFadeFrames);
            out[2 * k + ch] = v;
        }
        if (fade) --fade;
        last[0] = out[2 * k];
        last[1] = out[2 * k + 1];
        phase += step;
        const double whole = std::floor(phase);
        at += (unsigned long long)whole;
        phase -= whole;
    }
    if (!stretch) ring.read.store(at, std::memory_order_release);
    if (k < frames) {
        // Ran dry: what was playing fades to silence, and the ring fills to
        // the target before it plays again.
        if (log) ++stats.ran_dry;
        // Always in the log, each one (rare: nothing to cost): the sound's
        // gap, the frame it came at and how long the SPU2 had sent nothing -
        // a player's session shows its own dropouts.
        {
            const auto since_batch = std::chrono::steady_clock::now() - last_batch;
            const double quiet_ms = std::chrono::duration<double, std::milli>(since_batch).count();
            std::fprintf(stderr, "[audio] ran dry at frame %llu (no sound from the SPU2 for %.1f ms)\n",
                         (unsigned long long)EeFrames(), quiet_ms);
            // On the profiler's timeline too: every lane at that moment.
            if (timeline::On()) timeline::Instant("sound ran dry (ms quiet)", timeline::Now(), u64(quiet_ms));
        }
        for (unsigned n = 0; k < frames; ++k, ++n) {
            const float g = n < kFadeFrames ? float(kFadeFrames - n) / float(kFadeFrames) : 0.0f;
            out[2 * k] = last[0] * g;
            out[2 * k + 1] = last[1] * g;
        }
        last[0] = last[1] = 0;
        buffering = true;
    }
    // PS2HOST_AUDIO_OUT_RAW=file: what the device is given (before a mute),
    // raw stereo float32 at 48 kHz - the rate control's and the time-stretch's
    // output checked without anyone listening.
    static std::FILE* const out_raw = [] {
        const char* path = std::getenv("PS2HOST_AUDIO_OUT_RAW");
        return path ? std::fopen(path, "wb") : nullptr;
    }();
    if (out_raw) std::fwrite(out, sizeof(float), 2 * std::size_t(frames), out_raw);
    if (mute) std::fill(out, out + 2 * frames, 0.0f);
    if (log) {
        const int ms = int(available * 1000 / kRate);
        AtomicMin(stats.fewest_ms, ms);
        AtomicMax(stats.most_ms, ms);
    }
}

// PS2HOST_AUDIO_LOG: every two seconds, from the writer's side.
void LogStats(Device& d) {
    static auto since = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - since < std::chrono::seconds(2)) return;
    since = now;
    Stats& s = d.stats;
    const int fewest = s.fewest_ms.exchange(1 << 30);
    std::fprintf(stderr, "[audio] %u batches, longest wait %.1f ms; ring %d-%d ms (target %u), ran dry %u times, "
                         "%llu frames dropped, rate %.4f-%.4f\n",
                 s.batches.exchange(0), s.longest_ms.exchange(0), fewest == (1 << 30) ? 0 : fewest, s.most_ms.exchange(0), d.target_frames * 1000 / kRate, s.ran_dry.exchange(0), s.dropped.exchange(0),
                 s.stretch_min.exchange(1), s.stretch_max.exchange(1));
}

// ---------------------------------------------------------------- WASAPI

// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, without ksuser.lib.
const GUID kFloatFormat = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};

template <typename T>
void Release(T*& p) {
    if (p) p->Release();
    p = nullptr;
}

// Plays until stopped; false if the device could not be opened at all (the
// caller falls back to waveOut). A device that goes away (headphones pulled)
// is opened again - the default one, whatever it now is.
bool RunWasapi(Device& d) {
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return false;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    bool ever = false;
    while (!d.stop) {
        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* device = nullptr;
        IAudioClient* client = nullptr;
        IAudioRenderClient* render = nullptr;
        ISimpleAudioVolume* volume = nullptr;
        bool ok = SUCCEEDED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                             __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator))) &&
                  SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device)) &&
                  SUCCEEDED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                             reinterpret_cast<void**>(&client)));
        UINT32 buffer_frames = 0;
        if (ok) {
            // 48 kHz float stereo, the system converting to its mix format
            // (another rate, more channels) where that differs.
            WAVEFORMATEXTENSIBLE f = {};
            f.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
            f.Format.nChannels = 2;
            f.Format.nSamplesPerSec = kRate;
            f.Format.wBitsPerSample = 32;
            f.Format.nBlockAlign = 8;
            f.Format.nAvgBytesPerSec = kRate * 8;
            f.Format.cbSize = sizeof f - sizeof f.Format;
            f.Samples.wValidBitsPerSample = 32;
            f.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
            f.SubFormat = kFloatFormat;
            const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            ok = SUCCEEDED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 200000 /* 20 ms */, 0,
                                              &f.Format, nullptr)) &&
                 SUCCEEDED(client->SetEventHandle(event)) && SUCCEEDED(client->GetBufferSize(&buffer_frames)) &&
                 SUCCEEDED(client->GetService(__uuidof(IAudioRenderClient), reinterpret_cast<void**>(&render)));
        }
        if (ok) {
            if (SUCCEEDED(client->GetService(__uuidof(ISimpleAudioVolume), reinterpret_cast<void**>(&volume)))) {
                // PS2HOST_AUDIO_RESET_VOLUME=1: this program's volume in the
                // mixer back to full (an earlier build's mute set it to
                // nothing, and the mixer keeps it).
                if (std::getenv("PS2HOST_AUDIO_RESET_VOLUME")) volume->SetMasterVolume(1.0f, nullptr);
                float level = 1;
                volume->GetMasterVolume(&level);
                if (!ever)
                    std::fprintf(stderr, "[audio] playing (WASAPI, %.0f ms buffer, %u ms target); this program's "
                                         "volume in the system's mixer %.0f%%\n",
                                 1000.0 * buffer_frames / kRate, d.target_frames * 1000 / kRate, 100.0 * level);
            }
            ever = true;
            d.opened.store(1);
            BYTE* out = nullptr;
            if (SUCCEEDED(render->GetBuffer(buffer_frames, &out)))
                render->ReleaseBuffer(buffer_frames, AUDCLNT_BUFFERFLAGS_SILENT);
            ok = SUCCEEDED(client->Start());
        }
        while (ok && !d.stop) {
            WaitForSingleObject(event, 100);
            UINT32 padding = 0;
            if (FAILED(client->GetCurrentPadding(&padding))) break;      // the device went away
            const UINT32 room = buffer_frames - padding;
            if (!room) continue;
            BYTE* out = nullptr;
            if (FAILED(render->GetBuffer(room, &out))) break;
            d.Render(reinterpret_cast<float*>(out), room);
            render->ReleaseBuffer(room, 0);
        }
        if (client) client->Stop();
        Release(volume);
        Release(render);
        Release(client);
        Release(device);
        Release(enumerator);
        if (!ever) break;                   // never opened: waveOut instead
        if (!d.stop) std::this_thread::sleep_for(std::chrono::milliseconds(500));   // a new default device
    }
    CloseHandle(event);
    CoUninitialize();
    return ever;
}

// ---------------------------------------------------------------- waveOut

void RunWaveOut(Device& d) {
    constexpr int kBuffers = 4;
    constexpr unsigned kFrames = 480;           // 10 ms each
    WAVEFORMATEX format = {};
    format.wFormatTag = WAVE_FORMAT_PCM;
    format.nChannels = 2;
    format.nSamplesPerSec = kRate;
    format.wBitsPerSample = 16;
    format.nBlockAlign = 4;
    format.nAvgBytesPerSec = kRate * 4;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HWAVEOUT out = nullptr;
    if (waveOutOpen(&out, WAVE_MAPPER, &format, DWORD_PTR(event), 0, CALLBACK_EVENT) != MMSYSERR_NOERROR) {
        CloseHandle(event);
        d.opened.store(-1);
        return;
    }
    std::fprintf(stderr, "[audio] playing (waveOut, %u ms target)\n", d.target_frames * 1000 / kRate);
    d.opened.store(1);
    WAVEHDR headers[kBuffers] = {};
    std::vector<short> data[kBuffers];
    std::vector<float> scratch(kFrames * 2);
    for (int i = 0; i < kBuffers; ++i) {
        data[i].assign(kFrames * 2, 0);
        headers[i].lpData = reinterpret_cast<LPSTR>(data[i].data());
        headers[i].dwBufferLength = kFrames * 4;
        headers[i].dwFlags = WHDR_DONE;
    }
    while (!d.stop) {
        for (int i = 0; i < kBuffers; ++i) {
            WAVEHDR& h = headers[i];
            if (!(h.dwFlags & WHDR_DONE)) continue;
            if (h.dwFlags & WHDR_PREPARED) waveOutUnprepareHeader(out, &h, sizeof h);
            d.Render(scratch.data(), kFrames);
            for (unsigned k = 0; k < kFrames * 2; ++k)
                data[i][k] = short(std::lrint(std::clamp(scratch[k], -1.0f, 1.0f) * 32767.0f));
            h.dwFlags = 0;
            waveOutPrepareHeader(out, &h, sizeof h);
            waveOutWrite(out, &h, sizeof h);
        }
        WaitForSingleObject(event, 20);
    }
    waveOutReset(out);
    for (WAVEHDR& h : headers)
        if (h.dwFlags & WHDR_PREPARED) waveOutUnprepareHeader(out, &h, sizeof h);
    waveOutClose(out);
    CloseHandle(event);
}

}  // namespace

void CloseAudio() { D().Close(); }

bool OpenAudio() {
    Device& d = D();
    d.mute = std::getenv("PS2HOST_AUDIO_MUTE") != nullptr;
    d.log = std::getenv("PS2HOST_AUDIO_LOG") != nullptr;
    if (const char* ms = std::getenv("PS2HOST_AUDIO_LATENCY_MS"))
        d.target_frames = unsigned(kRate * std::clamp(std::atoi(ms), 20, 250) / 1000);
    if (const char* reach = std::getenv("PS2HOST_AUDIO_STRETCH"))
        d.slow_reach = std::clamp(std::atof(reach), kMaxStretch, 0.25);
    // A reach past the rate control's own (the recorder's): time-stretched,
    // the pitch kept (Device::StretchHop).
    d.stretch = d.slow_reach > kMaxStretch;
    for (unsigned i = 0; i < 2 * Device::kHop; ++i)
        d.window[i] = float(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * double(i) / double(2 * Device::kHop)));
    const bool wave_only = std::getenv("PS2HOST_AUDIO_WAVEOUT") != nullptr;
    d.thread = std::thread([&d, wave_only] {
        timeline::NameThread("audio");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        if (wave_only || !RunWasapi(d)) RunWaveOut(d);
    });
    // Until the thread says whether a device opened.
    while (d.opened.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (d.opened.load() < 0) {
        d.stop = true;
        d.thread.join();
        return false;
    }
    d.open = true;
    return true;
}

bool OpenWavDump(const std::string& path) {
    Device& d = D();
    d.wav = std::fopen(path.c_str(), "wb");
    if (!d.wav) return false;
    d.WriteHeader(0);
    return true;
}

bool AudioActive() {
    Device& d = D();
    return d.open || d.wav;
}

namespace {
std::atomic<bool> g_silenced{false};
}  // namespace

void SetAudioSilenced(bool on) { g_silenced.store(on, std::memory_order_relaxed); }

void AudioFrames(const short* frames, unsigned count) {
    Device& d = D();
    // SetAudioSilenced: the output faded to silence and back, 20 ms each way
    // (no click), the device and the WAV alike.
    static thread_local std::vector<short> quiet;
    static float gain = 1.0f;
    const float target = g_silenced.load(std::memory_order_relaxed) ? 0.0f : 1.0f;
    if (gain != target || target == 0.0f) {
        constexpr float kStep = 1.0f / 960.0f;      // 20 ms at 48 kHz
        quiet.assign(frames, frames + 2 * std::size_t(count));
        for (unsigned i = 0; i < count; ++i) {
            if (gain < target) gain = std::min(target, gain + kStep);
            if (gain > target) gain = std::max(target, gain - kStep);
            quiet[2 * i] = short(float(quiet[2 * i]) * gain);
            quiet[2 * i + 1] = short(float(quiet[2 * i + 1]) * gain);
        }
        frames = quiet.data();
    }
    // PS2HOST_MUSIC_TEST=file.mp3: that MP3 played over the game from its
    // first sound (music.h's check).
    static const bool music_test = [] {
        if (const char* path = std::getenv("PS2HOST_MUSIC_TEST")) MusicPlay(path);
        return true;
    }();
    (void)music_test;
    // The host's music mixed in (music.h): into a copy, the SPU2's own as it is.
    static thread_local std::vector<short> mixed;
    if (MusicMixing()) {
        mixed.assign(frames, frames + 2 * std::size_t(count));
        MusicMix(mixed.data(), count);
        frames = mixed.data();
    }
    if (d.wav) {
        std::fwrite(frames, 4, count, d.wav);
        d.wav_frames += count;
    }
    if (!d.open) return;
    // The batch's time, always (a dropout's line says how long none came).
    const auto now = std::chrono::steady_clock::now();
    const auto previous = d.last_batch;
    d.last_batch = now;
    if (d.log) {
        if (previous.time_since_epoch().count())
            AtomicMax(d.stats.longest_ms, std::chrono::duration<double, std::milli>(now - previous).count());
        ++d.stats.batches;
        LogStats(d);
    }
    Ring& r = d.ring;
    const unsigned long long w = r.written.load(std::memory_order_relaxed);
    const unsigned long long room = kRingFrames - 4 - (w - r.read.load(std::memory_order_acquire));
    if (count > room) {
        // A burst the ring cannot hold (the emulation far ahead of the device:
        // virtual time, a catch-up): the newest are dropped.
        if (d.log) d.stats.dropped += count - room;
        count = unsigned(room);
    }
    float* data = r.data.data();
    for (unsigned k = 0; k < count; ++k) {
        const unsigned long long at = (w + k) % kRingFrames;
        data[2 * at] = frames[2 * k] * (1.0f / 32768.0f);
        data[2 * at + 1] = frames[2 * k + 1] * (1.0f / 32768.0f);
    }
    r.written.store(w + count, std::memory_order_release);
}

}  // namespace ps2host
