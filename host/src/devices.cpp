/*
 * Device registers with hardware meaning, stage one: just enough for code that
 * starts a transfer and waits for it, or waits for a vertical blank, to go on.
 *
 * DMA: setting a channel's STR bit starts a transfer; here it completes at once
 *      - the bit clears and the channel's interrupt status is raised. VIF0, VIF1
 *      and GIF transfers are walked (dma.cpp), chains included: VIF1's data
 *      goes to its VIFcode decoder, the rest is counted. Nothing reaches a GS
 *      yet.
 * GIF: while PATH3 is masked, a PATH3 transfer's data waits in the GIF FIFO
 *      (16 quadwords deep), and GIF_STAT's FQC counts it - code handing PATH3
 *      over to VIF1 waits for the GIF to have taken its data before letting VIF1
 *      go. Unmasking drains it.
 * GS:  CSR reports a vertical blank on every read. Its field bit follows the
 *      frame in a handler and alternates elsewhere, so a wait for the next frame ends.
 * Timers: in host time, with their interrupts (timers.cpp).
 * VIF1: quadwords stored to its FIFO are decoded as VIFcodes (vif.cpp);
 *      MSKPATH3 shows in GIF_STAT's M3P bit, which code that hands PATH3 over
 *      waits on.
 *
 * Every register the game touches is counted for the report, so the next device
 * to implement is the one the game leans on.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <functional>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ps2host/flight.h"
#include "ps2host/dma.h"
#include "ps2host/timeline.h"
#ifdef PS2HOST_VULKAN
#include "ps2gpu/display.h"
#endif
#include "ps2host/gs.h"
#include "ps2host/ipu.h"
#include "ps2host/memory.h"
#include "ps2host/path3.h"
#include "ps2host/music.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/vif.h"
#include "ps2host/vu.h"
#include "ps2host/profile.h"

namespace ps2host {

namespace {

struct Channel {
    u32 base;
    const char* name;
    u32 status_bit;                 // its bit in D_STAT
    bool walked;                    // its transfers are followed (dma.cpp)
};

const Channel kChannels[] = {
    {0x10008000u, "VIF0", 0, true}, {0x10009000u, "VIF1", 1, true},
    {0x1000A000u, "GIF", 2, true}, {0x1000B000u, "IPU_FROM", 3, false},
    {0x1000B400u, "IPU_TO", 4, false}, {0x1000C000u, "SIF0", 5, false},
    {0x1000C400u, "SIF1", 6, false}, {0x1000C800u, "SIF2", 7, false},
    {0x1000D000u, "SPR_FROM", 8, true}, {0x1000D400u, "SPR_TO", 9, true},
};

// Register offsets within a channel.
constexpr u32 kMadr = 0x10, kQwc = 0x20, kTadr = 0x30, kAsr0 = 0x40, kAsr1 = 0x50;
constexpr u32 kGifFifoDepth = 16;

constexpr u32 kDStat = 0x1000E010u;

// D_STAT: writing 1 clears a status bit (0-15) and flips a mask bit (16-31), so
// what a store leaves is computed from what was there, kept here.
u32 d_stat = 0;

void SetDStat(u32 value) {
    d_stat = value;
    *reinterpret_cast<u32*>(GuestMemory().Translate(kDStat, 4)) = value;
}
constexpr u32 kGsCsr = 0x12001000u;
std::atomic<bool> g_gs_finish{false};       // CSR's FINISH (on_finish)
std::atomic<bool> g_gs_finish_held{false};  // a FINISH IMR masked, its interrupt not yet raised
constexpr u32 kGifStat = 0x10003020u;
constexpr u32 kGifStatM3P = 1u << 1;
constexpr u32 kGifStatFqcShift = 24, kGifStatFqc = 0x1Fu << kGifStatFqcShift;

// PATH3: GIF DMA data to the GS, held while VIF1 has PATH3 masked - it goes
// after the PATH2 data VIF1 sends meanwhile, as the GIF arbitrates.
//
// A mask takes effect only at the end of the GIF packet PATH3 is in - the one
// whose tag has EOP set - so unmasking and masking again at once lets exactly
// one EOP-ended group through. Burnout 3 queues a picture's texture uploads
// (161,280 words at the car select) on PATH3 while it is masked and opens a
// window like that before each group of draws: five groups, five windows,
// each texture slot refilled between the draws that use its contents.
// Releasing everything at the first window refilled every slot early, and the
// garage was drawn with whatever was uploaded last into its slots (the font).
Path3Queue g_path3_held;
bool g_path3_masked = false;

void Path3(const u32* words, u32 count, u32 from) {
    // Behind what is still held, even unmasked: the GIF keeps PATH3 in order.
    if (g_path3_masked || !g_path3_held.empty()) g_path3_held.Push(words, count);
    else GsWords(3, words, count, from);
}

/* The same from words `owner` keeps (VIF1's worker's copy): held, not copied. */
void Path3Kept(const u32* words, u32 count, u32 from, std::shared_ptr<const void> owner) {
    if (g_path3_masked || !g_path3_held.empty()) g_path3_held.Push(words, count, std::move(owner));
    else GsWords(3, words, count, from);
}

void ReleasePath3(bool all) {
    g_path3_held.ReleaseBlock(all, [](const u32* words, std::size_t count) {
        GsWords(3, words, u32(count));
    });
}

u32* Register(u32 address) { return reinterpret_cast<u32*>(GuestMemory().Translate(address, 4)); }

// The scratchpad channels: SADR (base + 0x80) is the scratchpad address.
// SPR_FROM copies QWC quadwords from it to MADR; SPR_TO copies from memory
// (normal or a source chain) into it.
constexpr u32 kSadr = 0x80;

// MFIFO: with D_CTRL's MFD set, SPR_FROM writes into a ring in main memory
// (D_RBOR, its size less 16 in D_RBSR) that VIF1 (MFD 2) or the GIF (MFD 3)
// drains as a source chain. Transfers end at once here, so the ring is
// drained as SPR_FROM fills it, and a drain channel caught up with the
// writer stays started (STR) until its chain ends.
constexpr u32 kDCtrl = 0x1000E000u, kDRbsr = 0x1000E040u, kDRbor = 0x1000E050u;
constexpr u32 kVif1Base = 0x10009000u, kGifBase = 0x1000A000u, kSprFromBase = 0x1000D000u;

// The channel draining the MFIFO ring, 0 when there is none.
u32 MfifoDrain() {
    const u32 mfd = (*Register(kDCtrl) >> 2) & 3;
    if (mfd == 2) return kVif1Base;
    if (mfd == 3) return kGifBase;
    return 0;
}

DmaRing MfifoRing() {
    const u32 mask = *Register(kDRbsr) | 0xFu;
    const u32 base = *Register(kDRbor) & ~mask;
    return {base, mask, *Register(kSprFromBase + kMadr)};
}

// How the last walked transfer ended (Walk), for its CHCR write.
bool g_walk_waiting = false;

// The drain channel, if started, takes what SPR_FROM put in the ring.
void DrainMfifo();

// Main RAM or the scratchpad, with nothing watching stores: no hooks to run,
// so a copy may go through pointers.
bool Plain(const Memory& m, u32 address) {
    return !m.watching() && ((address & 0x1FFFFFFFu) < 0x10000000u || (address >> 28) == 0x7);
}

std::string Scratchpad(const Channel& ch, u32 chcr, bool describe) {
    Memory& m = GuestMemory();
    u32 sadr = u32(m.Read(ch.base + kSadr, 4)) & 0x3FF0u;
    const u32 madr = u32(m.Read(ch.base + kMadr, 4)), qwc = u32(m.Read(ch.base + kQwc, 4));
    char text[160];
    if (ch.base == 0x1000D000u) {                       // SPR_FROM
        if ((chcr >> 2) & 3) return "chain mode is not modelled (nothing copied)";
        const bool mfifo = MfifoDrain() != 0;
        const DmaRing ring = MfifoRing();
        auto destination = [mfifo, &ring](u32 address) {
            if (!mfifo) return address;
            return ring.base | (address & ring.mask);
        };
        // Up to the scratchpad's end at a time (where SADR wraps), and in the
        // MFIFO's ring up to its end (where the address wraps); a quadword at
        // a time where it is not plain memory, or the ring's mask is not one
        // run of bits. (The ring a quadword at a time - four reads and four
        // writes through the devices' path each - was 16% of the EE's time
        // in DoC's cutscenes, which send all they draw through the MFIFO.)
        const bool ring_runs = mfifo && ((ring.mask + 1) & ring.mask) == 0;
        for (u32 i = 0; i < 16 * qwc;) {
            const u32 from = kScratchpadBase + ((sadr + i) & 0x3FF0u);
            u32 run = std::min(16 * qwc - i, kScratchpadBase + 0x4000u - from);
            const u32 to_address = destination(madr + i);
            if (ring_runs) run = std::min(run, ring.mask + 1 - (to_address & ring.mask));
            const bool direct = !mfifo || ring_runs;
            u8* to = direct && Plain(m, to_address) ? m.Translate(to_address, run) : nullptr;
            if (const u8* source = to ? m.Translate(from, run) : nullptr) {
                std::memmove(to, source, run);
                i += run;
                continue;
            }
            for (u32 k = 0; k < 16; k += 4) m.Write(destination(madr + i) + k, m.Read(from + k, 4), 4);
            i += 16;
        }
        *Register(ch.base + kMadr) = destination(madr + 16 * qwc);
        *Register(ch.base + kQwc) = 0;
        *Register(ch.base + kSadr) = (sadr + 16 * qwc) & 0x3FF0u;
        if (mfifo) DrainMfifo();
        if (!describe) return {};
        std::snprintf(text, sizeof text, "%u quadwords from scratchpad 0x%04X", unsigned(qwc), unsigned(sadr));
        return text;
    }
    DmaChannelState state{chcr, madr, qwc, u32(m.Read(ch.base + kTadr, 4)),
                          u32(m.Read(ch.base + kAsr0, 4)), u32(m.Read(ch.base + kAsr1, 4))};
    u8* scratchpad = Plain(m, kScratchpadBase) ? m.Translate(kScratchpadBase, kScratchpadSize) : nullptr;
    const DmaOutcome outcome = SendDmaBlocks(state, [&sadr, scratchpad](const u32* words, u32 count, u32 from) {
        if (scratchpad) {
            // Up to the scratchpad's end at a time (where SADR wraps).
            for (u32 i = 0; i < count;) {
                const u32 at = sadr & 0x3FFCu;
                const u32 n = std::min(count - i, (0x4000u - at) / 4);
                std::memcpy(scratchpad + at, &words[i], 4 * std::size_t(n));
                i += n;
                sadr = (sadr + 4 * n) & 0x3FFFu;
            }
            if (count) g_dma_source = from + 4 * (count - 1);
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            g_dma_source = from + 4 * i;
            GuestMemory().Write(kScratchpadBase + (sadr & 0x3FFCu), words[i], 4);
            sadr = (sadr + 4) & 0x3FFFu;
        }
    });
    *Register(ch.base + kMadr) = state.madr;
    *Register(ch.base + kQwc) = state.qwc;
    *Register(ch.base + kTadr) = state.tadr;
    *Register(ch.base + kSadr) = sadr & 0x3FF0u;
    *Register(ch.base) = state.chcr;
    if (!describe) return {};
    std::snprintf(text, sizeof text, "%llu quadwords to scratchpad", static_cast<unsigned long long>(outcome.quadwords));
    return text;
}

// GIF_STAT as VIF1's worker will leave it, worked out on the EE's thread, so
// a read need not wait for the worker (Vif1Guess). Burnout 3 starts each
// display-list packet by waiting for VIF1, VU1 and the GIF to be idle; with
// its transfers ending as they start, every wait was the EE waiting for all
// the worker had - ~15% of the EE's time at a race's start, the pictures it
// missed. Only the worker changes GIF_STAT: VIF1's MSKPATH3 (from the FIFO or
// a transfer) and a GIF transfer held behind the mask filling the FIFO. The
// EE follows the FIFO's commands and the GIF transfers itself, and takes a
// VIF1 transfer to leave GIF_STAT as the one before it left it. Each guess
// is checked on the worker, in turn; a wrong one ends guessing.
struct GifShadow {
    bool known = false;
    u32 value = 0;
};
GifShadow g_gif_shadow;                         // the EE's
std::atomic<u32> g_gif_after_vif1{0};           // the worker's: GIF_STAT as the last VIF1 transfer left it
std::atomic<bool> g_gif_after_known{false};
// The EE's: the register last answered by a guess, nothing it follows
// queued since - read again, the game is waiting for it to change.
u32 g_guessed_last = 0;
std::atomic<u64> g_guesses{0}, g_wrong{0};
std::atomic<bool> g_guessing_off{false};
bool g_check_guesses = false;

bool Shadowing() { return g_check_guesses || Vif1Async(); }

// With nothing queued, GIF_STAT is what memory holds (a check takes the
// worker to be always behind: only its guesses count).
void GifShadowFromMemory() {
    if (!g_check_guesses && !Vif1Busy()) g_gif_shadow = {true, *Register(kGifStat)};
}

void ShadowMask(bool masked) {
    u32& v = g_gif_shadow.value;
    v = masked ? (v | kGifStatM3P) : (v & ~(kGifStatM3P | kGifStatFqc));
}

u32 HeldInFifo(u64 quadwords) { return quadwords < kGifFifoDepth ? u32(quadwords) : kGifFifoDepth; }

// A VIF1 or GIF chain's words as the EE walked it, for VIF1's worker (Walk).
// Kept in a pool: a race walks a hundred chains a frame, and a vector made
// for each grew by reallocating for each of its runs - a sixth of the EE's
// time went to copying them about.
struct ChainCopy {
    std::vector<u32> words;
    std::vector<std::pair<u32, u32>> runs;      // (count, from) each, in order
};
std::mutex g_chain_pool_lock;
std::vector<ChainCopy*> g_chain_pool;

std::shared_ptr<ChainCopy> NewChainCopy() {
    ChainCopy* copy = nullptr;
    {
        std::lock_guard<std::mutex> hold(g_chain_pool_lock);
        if (!g_chain_pool.empty()) {
            copy = g_chain_pool.back();
            g_chain_pool.pop_back();
        }
    }
    if (!copy) {
        copy = new ChainCopy;
        copy->words.reserve(1u << 16);
        copy->runs.reserve(1024);
    }
    copy->words.clear();            // (the capacity stays)
    copy->runs.clear();
    return std::shared_ptr<ChainCopy>(copy, [](ChainCopy* done) {
        std::lock_guard<std::mutex> hold(g_chain_pool_lock);
        if (g_chain_pool.size() < 16) g_chain_pool.push_back(done);
        else delete done;
    });
}

// The words copied for VIF1's worker (Walk), for the frames line.
u64 g_chain_words = 0;

// The late_readback setting (off unless set; a game's port may turn it on):
// a read-back from GS memory answered with the last one finished to the same
// place and of the same size - a frame or so old - while this one is done on
// the GS thread at its place in the stream, for the next. Otherwise the EE
// waits for VIF1's worker, the GS thread and the GPU to finish all before it:
// DoC's gameplay reads two small depth boxes back a frame (a light's
// visibility, by their look), 14% of the EE's time waiting. Not as the
// console: the game sees the boxes a frame late. Only in real time, with the
// GS and VIF1 on threads of their own (a --virtual-time run stays exact).
// A game reads all but the transfer's last quadwords by DMA, the rest through
// VIF1's FIFO (DoC: 5 of a box's 221): those are answered late as well.
struct LateReads {
    std::vector<u8> answer;                             // the newest finished
    std::vector<u8> answer_rest;                        // ...and what the FIFO gave after it
    std::deque<std::shared_ptr<GsLateRead>> queued;     // oldest first
};
std::map<u64, LateReads> g_late_reads;                  // by (place, size)
std::deque<u8> g_fifo_rest;                             // what the FIFO gives next, read already

bool LateReadBack() {
    static const bool on = Setting("late_readback", "off") == "on";
    return on && Vif1Async() && GsThreaded();
}

// --gs-step: the answer is the previous read of its kind, always (waited for
// if the GS has not finished it) - the newest finished would depend on the
// PC's timing. In a recorded DoC session's replay, about 1500 reads answered
// so, none waited for.
void WaitForRead(GsLateRead& read) {
    if (read.done.load(std::memory_order_acquire)) return;
    Timed timed(Section::GsWait);
    while (!read.done.load(std::memory_order_acquire)) {
        // A worker that failed skips the read: its failure is thrown here.
        if (!Vif1Busy()) JoinVif1("late read");
        std::this_thread::yield();
    }
}

// Only small read-backs are answered late: a game that reads the whole
// picture back (DoC, at a transition: 512x448 in two parts, to fade from it)
// needs this one, not the last - answered late, DoC faded from the menu of
// the transition before. DoC's light boxes are at most 10.5 KB.
// [ZeroLabs 2026-11-16] late_readback_max (KB, 16 by default): the largest
// read answered late. DoC's first boss (Dragonfly GIL) reads 128-142 KB back
// every frame: waited for, its fight ran at 30 pictures a second.
std::size_t LateMaxBytes() {
    static const std::size_t kb = [] {
        const long value = std::atol(Setting("late_readback_max", "16").c_str());
        return value > 0 ? std::size_t(value) : std::size_t(16);
    }();
    return kb * 1024;
}

u64 LateKey(u32 madr, std::size_t bytes) { return u64(madr) << 32 | u64(bytes); }

bool AnsweredLate(u32 madr, std::vector<u8>& bytes) {
    if (!LateReadBack() || bytes.size() > LateMaxBytes()) return false;
    LateReads& reads = g_late_reads[LateKey(madr, bytes.size())];
    // --gs-step: the oldest queued (the previous read; only one is queued).
    if (GsStep() && !reads.queued.empty()) {
        std::shared_ptr<GsLateRead> previous = reads.queued.front();
        WaitForRead(*previous);
        reads.answer = std::move(previous->data);
        reads.answer_rest = std::move(previous->rest);
        reads.queued.pop_front();
    }
    // The newest finished read becomes the answer; older ones are dropped.
    for (std::size_t i = reads.queued.size(); i-- > 0;) {
        if (!reads.queued[i]->done.load(std::memory_order_acquire)) continue;
        reads.answer = std::move(reads.queued[i]->data);
        reads.answer_rest = std::move(reads.queued[i]->rest);
        reads.queued.erase(reads.queued.begin(), reads.queued.begin() + std::ptrdiff_t(i) + 1);
        break;
    }
    // Nothing to answer with yet: this one exact, waited for.
    if (reads.answer.size() != bytes.size()) return false;
    std::memcpy(bytes.data(), reads.answer.data(), bytes.size());
    g_fifo_rest.assign(reads.answer_rest.begin(), reads.answer_rest.end());
    auto read = std::make_shared<GsLateRead>();
    read->data.resize(bytes.size());
    reads.queued.push_back(read);
    // In order behind what VIF1's worker still has (the transfer's registers).
    Vif1Run([read] { GsReadInto(read); });
    return true;
}

// A read waited for (the GS synced): the transfer's rest read now too, for the
// FIFO to give, and both kept as the answer for the next of its kind.
void KeepForLate(u32 madr, const std::vector<u8>& bytes) {
    if (!LateReadBack() || bytes.size() > LateMaxBytes()) return;
    LateReads& reads = g_late_reads[LateKey(madr, bytes.size())];
    reads.answer = bytes;
    reads.answer_rest = gs::TheGs().ReadRest();
    g_fifo_rest.assign(reads.answer_rest.begin(), reads.answer_rest.end());
}

// Walks a started transfer and leaves the registers as it would; returns a
// note (when `describe`: a transfer is noted only the first time).
std::string Walk(const Channel& ch, u32 chcr, bool describe) {
    Memory& m = GuestMemory();
    g_walk_waiting = false;
    if (ch.base == 0x1000D000u || ch.base == 0x1000D400u) return Scratchpad(ch, chcr, describe);
    // VIF1 with DIR 0 runs the other way: what the GS sends back (TRXDIR 1),
    // into memory at MADR. Everything queued before it lands first.
    if (ch.base == kVif1Base && !(chcr & 1)) {
        const u32 madr = u32(m.Read(ch.base + kMadr, 4)), qwc = u32(m.Read(ch.base + kQwc, 4));
        std::vector<u8> bytes(std::size_t(qwc) * 16);
        const auto read_from = std::chrono::steady_clock::now();
        const bool late = AnsweredLate(madr, bytes);
        if (!late) {
            JoinVif1();
            SyncGs();
            gs::TheGs().ReadTransfer(bytes.data(), u32(bytes.size()));
            KeepForLate(madr, bytes);
        }
        // Flight d: a read-back by DMA - its bytes, and its microseconds << 1
        // | 1 when answered late (no wait for the GS).
        const auto read_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - read_from).count();
        flight::Event('d', u32(bytes.size()), (u32(read_us) << 1) | (late ? 1u : 0u));
        m.WriteBytes(madr, bytes.data(), bytes.size());
        *Register(ch.base + kMadr) = madr + 16 * qwc;
        *Register(ch.base + kQwc) = 0;
        if (!describe) return {};
        return std::to_string(qwc) + " quadwords from the GS";
    }
    DmaChannelState state{chcr, u32(m.Read(ch.base + kMadr, 4)), u32(m.Read(ch.base + kQwc, 4)),
                          u32(m.Read(ch.base + kTadr, 4)), u32(m.Read(ch.base + kAsr0, 4)),
                          u32(m.Read(ch.base + kAsr1, 4))};
    // A run of words at a time, each handed on directly.
    auto to_vif = [](VifStream& vif) {
        return [&vif](const u32* words, u32 count, u32 from) { vif.Words(words, count, from); };
    };
    DmaBlockSink sink = [](const u32*, u32, u32) {};
    if (ch.base == 0x10008000u) sink = to_vif(Vif0());
    if (ch.base == 0x10009000u) sink = to_vif(Vif1());
    if (ch.base == 0x1000A000u) sink = Path3;
    // With VIF1's worker, VIF1's and the GIF's words are copied as the chain
    // is walked and handed to it in a command (the transfer ends here, as on
    // the console its data is taken).
    const bool queued = Vif1Async() && (ch.base == 0x10009000u || ch.base == 0x1000A000u);
    auto copy = queued ? NewChainCopy() : nullptr;
    if (queued)
        sink = [copy](const u32* words, u32 count, u32 from) {
            copy->words.insert(copy->words.end(), words, words + count);
            copy->runs.emplace_back(count, from);
            g_chain_words += count;
        };
    char text[160] = "";
    try {
        Timed timed(Section::Dma);      // (VU1 and the GS, which it drives, timed apart)
        // The GIF takes no chain tags (TTE): dma.h.
        const bool tags = ch.base != 0x1000A000u;
        const bool drains = MfifoDrain() == ch.base;
        const DmaRing ring = MfifoRing();
        const DmaOutcome outcome = SendDmaBlocks(state, sink, 1u << 16, tags, drains ? &ring : nullptr);
        g_walk_waiting = outcome.waiting;
        if (describe)
            std::snprintf(text, sizeof text, "%llu quadwords, %u tags%s",
                      static_cast<unsigned long long>(outcome.quadwords), outcome.tags,
                      outcome.ended ? "" : ", stopped: the chain does not end");
        const bool gif = ch.base == 0x1000A000u, vif1 = ch.base == 0x10009000u;
        const u64 quadwords = outcome.quadwords;
        auto fifo = [gif, quadwords] {
            if (gif && (*Register(kGifStat) & kGifStatM3P))
                *Register(kGifStat) = (*Register(kGifStat) & ~kGifStatFqc) | (HeldInFifo(quadwords) << kGifStatFqcShift);
        };
        auto learn = [vif1] {
            if (!vif1) return;
            g_gif_after_vif1 = *Register(kGifStat);
            g_gif_after_known = true;
        };
        if (Shadowing() && (gif || vif1)) {
            GifShadowFromMemory();
            g_guessed_last = 0;             // a read from here on asks again
            if (vif1) {
                g_gif_shadow = {g_gif_after_known.load(), g_gif_after_vif1.load()};
            } else if (g_gif_shadow.known && (g_gif_shadow.value & kGifStatM3P)) {
                g_gif_shadow.value = (g_gif_shadow.value & ~kGifStatFqc) | (HeldInFifo(quadwords) << kGifStatFqcShift);
            }
        }
        if (queued) {
            // PS2HOST_VIF1_DUMP=<words in hex>:<file>[:<n>]: the nth (1 unless said)
            // VIF1 transfer of that size, its words as the worker takes them (raw
            // little-endian words).
            struct Vif1Dump { u32 words = 0; std::string path; u32 nth = 1; };
            static const Vif1Dump vif1_dump = [] {
                Vif1Dump d;
                const char* text = std::getenv("PS2HOST_VIF1_DUMP");
                const char* colon = text ? std::strchr(text, ':') : nullptr;
                if (!colon) return d;
                d.words = u32(std::strtoul(text, nullptr, 16));
                d.path = std::string(colon + 1);
                const std::size_t second = d.path.rfind(':');
                if (second != std::string::npos && second > 1) {
                    d.nth = u32(std::strtoul(d.path.c_str() + second + 1, nullptr, 10));
                    d.path.resize(second);
                }
                return d;
            }();
            static bool vif1_dumped = false;
            static u32 vif1_seen = 0;
            if (!gif && vif1_dump.words && !vif1_dumped && copy->words.size() == vif1_dump.words &&
                ++vif1_seen == vif1_dump.nth) {
                vif1_dumped = true;
                if (std::FILE* f = std::fopen(vif1_dump.path.c_str(), "wb")) {
                    std::fwrite(copy->words.data(), 4, copy->words.size(), f);
                    std::fclose(f);
                }
            }
            Vif1Run([copy, gif, fifo, learn] {
                flight::Event('V', gif ? 2 : 1, u32(copy->words.size()));
                const u32* at = copy->words.data();
                for (const auto& [count, from] : copy->runs) {
                    if (gif) Path3Kept(at, count, from, copy);
                    else Vif1().Words(at, count, from);
                    at += count;
                }
                fifo();
                learn();
                flight::Event('W', gif ? 2 : 1);
            });
        } else {
            fifo();
            learn();
        }
    } catch (const MemoryFault& fault) {
        std::snprintf(text, sizeof text, "stopped: read outside memory at 0x%08X", unsigned(fault.address));
    }
    *Register(ch.base + kMadr) = state.madr;
    *Register(ch.base + kQwc) = state.qwc;
    *Register(ch.base + kTadr) = state.tadr;
    *Register(ch.base + kAsr0) = state.asr0;
    *Register(ch.base + kAsr1) = state.asr1;
    *Register(ch.base) = state.chcr;
    return text;
}

void DrainMfifo() {
    const u32 base = MfifoDrain();
    if (base == 0) return;
    const u32 chcr = *Register(base);
    if (!(chcr & 0x100u)) return;       // not started yet: it walks the ring when it is
    for (const Channel& ch : kChannels) {
        if (ch.base != base) continue;
        Walk(ch, chcr, false);
        // The flag is the drain's, not SPR_FROM's, whose CHCR write runs this.
        const bool waiting = g_walk_waiting;
        g_walk_waiting = false;
        if (waiting) return;            // caught up with SPR_FROM again
        *Register(base) &= ~0x100u;     // its chain ended
        SetDStat(d_stat | (1u << ch.status_bit));
        PostDmac(ch.status_bit);
        return;
    }
}
constexpr u32 kVif1Fifo = 0x10005000u;

}  // namespace

// [ZeroLabs 2026-11-16] run.h's: late reads go without a wait for the GPU.
bool LateReadsDeferred() { return LateReadBack() && !GsStep(); }

// [ZeroLabs 2026-11-16] run.h's LateStoreImage: a game's read-back routine
// answered by the last finished read of the same transfer, the next one
// queued on the GS thread. By (BITBLTBUF, TRXREG, its place among the frame's
// reads of those); one queued at a time.
namespace {
struct StoreAnswers {
    std::vector<u8> answer;                     // the newest finished
    std::shared_ptr<GsLateRead> queued;         // the one on its way
};
std::map<std::tuple<u64, u64, u64>, StoreAnswers> g_store_answers;

std::size_t TransferBytes(u64 bitbltbuf, u64 trxreg) {
    const u32 psm = u32(bitbltbuf >> 24) & 0x3F;
    const std::size_t w = std::size_t(trxreg & 0xFFF), h = std::size_t((trxreg >> 32) & 0xFFF);
    std::size_t bits = 0;
    switch (psm) {
        case 0x00: case 0x30: bits = 32; break;                     // CT32, Z32
        case 0x01: case 0x31: bits = 24; break;                     // CT24, Z24
        case 0x02: case 0x0A: case 0x32: case 0x3A: bits = 16; break;
        case 0x13: case 0x1B: bits = 8; break;                      // T8, T8H
        case 0x14: case 0x24: case 0x2C: bits = 4; break;           // T4, T4HL, T4HH
        default: return 0;
    }
    return (w * h * bits / 8 + 15) / 16 * 16;
}
}  // namespace

bool LateStoreImage(u64 bitbltbuf, u64 trxpos, u64 trxreg, u32 destination) {
    if (!LateReadsDeferred()) return false;
    const std::size_t bytes = TransferBytes(bitbltbuf, trxreg);
    if (bytes == 0 || bytes > LateMaxBytes()) return false;
    // By its place among the frame's reads of this format and size (the 1st,
    // the 2nd...), not by where it reads: a game's light checks follow their
    // lights across the screen (TRXPOS changes every frame), and each frame's
    // n-th check is answered by the last frame's n-th - a frame late, as the
    // other late reads. A static one's place and position both stay.
    static u64 frame_seen = ~0ull;
    static std::map<std::pair<u64, u64>, u64> ordinals;
    if (EeFrames() != frame_seen) {
        frame_seen = EeFrames();
        ordinals.clear();
    }
    const u64 ordinal = ordinals[std::make_pair(bitbltbuf, trxreg)]++;
    StoreAnswers& slot = g_store_answers[std::make_tuple(bitbltbuf, trxreg, ordinal)];
    if (slot.queued && slot.queued->done.load(std::memory_order_acquire)) {
        slot.answer = std::move(slot.queued->data);
        slot.queued.reset();
    }
    const bool answered = slot.answer.size() == bytes;
    if (answered) GuestMemory().WriteBytes(destination, slot.answer.data(), bytes);
    if (!slot.queued) {
        // The transfer's registers, then the read, in turn with what VIF1
        // has queued (an A+D packet as the game's own routine sends).
        const u32 packet[20] = {4, 0x10000000u, 0xE, 0,
                                u32(bitbltbuf), u32(bitbltbuf >> 32), 0x50, 0,
                                u32(trxpos), u32(trxpos >> 32), 0x51, 0,
                                u32(trxreg), u32(trxreg >> 32), 0x52, 0,
                                1, 0, 0x53, 0};
        auto read = std::make_shared<GsLateRead>();
        read->data.resize(bytes);
        slot.queued = read;
        Vif1Run([packet, read] {
            GsWords(2, packet, 20);
            GsReadInto(read);
        });
    }
    return answered;
}

// [ZeroLabs 2026-11-16] AnswerFinishIn's routines (registered before the game runs).
std::vector<u32> g_finish_answered_in;
void AnswerFinishIn(u32 function) { g_finish_answered_in.push_back(function); }

namespace {
std::string g_frames_dir;
int g_frames_every = 30, g_frames_limit = 100, g_frames_written = 0;
u64 g_frames_from = 0;
}  // namespace

bool TakeGsFinishHeld() { return g_gs_finish_held.exchange(false); }

void DeliverGsFinish() {
    g_gs_finish = true;
    if (!(GsImr() & (1u << 9))) RaiseIntc(0);
    else g_gs_finish_held = true;
}

void SetFrameDumps(const std::string& dir, int every, int limit, u64 from) {
    g_frames_dir = dir;
    g_frames_every = every > 0 ? every : 1;
    g_frames_limit = limit;
    g_frames_from = from;
}

namespace {
long long g_trace_frame = -1;
std::function<void(u32*, u32, u32)> g_path2_filter;    // SetPath2Filter
std::function<bool(const u32*, u32)> g_path1_filter;   // SetPath1Filter
}  // namespace

void SetPath2Filter(std::function<void(u32* words, u32 count, u32 from)> filter) { g_path2_filter = std::move(filter); }
void SetPath1Filter(std::function<bool(const u32* words, u32 count)> filter) { g_path1_filter = std::move(filter); }

void SetGsTraceFrame(long long frame) { g_trace_frame = frame; }

namespace {
long long g_dump_frame = -1;
}  // namespace

void SetGsDumpFrame(long long frame) { g_dump_frame = frame; }

namespace {
u64 g_until_frame = 0;
bool g_until_reached = false;
}  // namespace

void SetUntilFrame(u64 frame) { g_until_frame = frame; }

namespace {
unsigned g_frame_times = 0;
u64 g_vif1_transfers = 0;       // DMA to VIF1 started: a game's frame of geometry, usually one each
}  // namespace

void SetFrameTimes(unsigned every) { g_frame_times = every; }

/* --frame-times: the frames since the last line, and how fast they went. */
void FrameTimes(u64 frame) {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last = Clock::now();
    static u64 last_frame = 0, last_transfers = 0, last_lost = 0, last_idle = 0, last_worker_us = 0, last_gs_us = 0;
    if (!g_frame_times || frame < last_frame + g_frame_times) return;
    const u64 lost = LostVblanks(), idle = IdleNanoseconds(), worker_us = Vif1BusyMicroseconds();
    const u64 gs_us = GsBusyMicroseconds();
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    char job_text[1024] = "";
    if (seconds > 0)
        std::snprintf(job_text, sizeof job_text, "%s, GS thread busy %d%%",
                      worker_us != last_worker_us
                          ? (", VIF1's worker busy " +
                             std::to_string(int(100.0 * double(worker_us - last_worker_us) / 1e6 / seconds + 0.5)) + "%")
                                .c_str()
                          : "",
                      int(100.0 * double(gs_us - last_gs_us) / 1e6 / seconds + 0.5));
    last_worker_us = worker_us;
    last_gs_us = gs_us;
    // The EE's waits for the worker, when it waited at all.
    static u64 last_join = 0, last_behind = 0, last_full = 0;
    u64 join = 0, behind = 0, full = 0;
    Vif1WaitMicroseconds(&join, &behind, &full);
    if (seconds > 0 && (join != last_join || behind != last_behind || full != last_full)) {
        const auto share = [&](u64 us) { return int(100.0 * double(us) / 1e6 / seconds + 0.5); };
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", EE waiting: joins %d%%, frames %d%%, room %d%%",
                      share(join - last_join), share(behind - last_behind), share(full - last_full));
    }
    last_join = join;
    last_behind = behind;
    last_full = full;
    static u64 last_gpu_us = 0;
    const u64 gpu_us = GpuBusyMicroseconds();
    if (gpu_us != last_gpu_us && seconds > 0) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", GPU busy %d%%",
                      int(100.0 * double(gpu_us - last_gpu_us) / 1e6 / seconds + 0.5));
    }
    last_gpu_us = gpu_us;
#ifdef PS2HOST_VULKAN
    if (ps2gpu::Display* display = WindowDisplay()) {
        const ps2gpu::Display::Pacing p = display->TakePacing();
        if (p.presents && seconds > 0) {
            const std::size_t used = std::strlen(job_text);
            std::snprintf(job_text + used, sizeof job_text - used,
                          ", presents %.1f/s every %.2f ms (jitter %.2f, longest %.1f)", double(p.presents) / seconds,
                          p.mean_ms, p.jitter_ms, p.longest_ms);
        }
    }
#endif
    static u64 last_guesses = 0;
    u64 guesses = 0, wrong = 0;
    Vif1Guesses(&guesses, &wrong);
    if (guesses != last_guesses) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", %llu status reads guessed (%llu wrong in all)",
                      (unsigned long long)(guesses - last_guesses), (unsigned long long)wrong);
    }
    last_guesses = guesses;
    static u64 last_chain_words = 0;
    if (g_chain_words != last_chain_words && seconds > 0) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", %.1f MB a second copied for VIF1's worker",
                      double(g_chain_words - last_chain_words) * 4 / 1e6 / seconds);
    }
    last_chain_words = g_chain_words;
    // Frames here are vertical blanks; a game that cannot keep up draws a
    // picture every other one (or less), which the VIF1 transfers show.
    {
        const std::string cpu = timeline::ThreadCpu();
        if (!cpu.empty()) {
            const std::size_t used = std::strlen(job_text);
            std::snprintf(job_text + used, sizeof job_text - used, "; CPU: %s", cpu.c_str());
        }
    }
    std::fprintf(stderr, "[frames] %llu-%llu: %.2f s, %.1f frames a second, %.1f VIF1 transfers a second%s\n",
                 static_cast<unsigned long long>(last_frame), static_cast<unsigned long long>(frame), seconds,
                 seconds > 0 ? double(frame - last_frame) / seconds : 0.0,
                 seconds > 0 ? double(g_vif1_transfers - last_transfers) / seconds : 0.0,
                 ((lost != last_lost ? ", " + std::to_string(lost - last_lost) + " vertical blanks lost (the EE busy through them)"
                                    : std::string()) +
                 (idle != last_idle && seconds > 0
                      ? ", EE idle " + std::to_string(int(100.0 * double(idle - last_idle) / 1e9 / seconds + 0.5)) + "%"
                      : std::string()) + job_text).c_str());
    last_lost = lost;
    last_idle = idle;
    last = now;
    last_frame = frame;
    last_transfers = g_vif1_transfers;
}
bool UntilFrameReached() { return g_until_reached; }

// F12 (or L3+R3): the next frame captured whole, for looking into what it
// drew - captures/<time>-frame<N>/ beside the PC settings: the picture at
// the internal resolution and at the PS2's, every drawing pass, GS local
// memory and the GS trace of the frame.
std::atomic<bool> g_capture_request{false};
long long g_capture_frame = -1;
std::string g_capture_dir;

void StartCapture(u64 frame) {
    namespace fs = std::filesystem;
    fs::path base = SettingsPath().empty() ? fs::path("captures") : fs::path(SettingsPath()).parent_path() / "captures";
    char name[64];
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &now);
    std::snprintf(name, sizeof name, "%04d%02d%02d-%02d%02d%02d-frame%llu", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<unsigned long long>(frame + 1));
    const fs::path dir = base / name;
    std::error_code error;
    fs::create_directories(dir / "passes", error);
    if (error) {
        std::fprintf(stderr, "[capture] no directory %s: %s\n", dir.string().c_str(), error.message().c_str());
        return;
    }
    g_capture_dir = dir.string();
    // Two frames: a game drawing a picture every other blank (Burnout 3)
    // draws nothing in one of them.
    // (PS2HOST_CAPTURE_FRAMES=n: n frames instead.)
    static const long long frames = std::getenv("PS2HOST_CAPTURE_FRAMES")
                                        ? std::max(1LL, std::atoll(std::getenv("PS2HOST_CAPTURE_FRAMES"))) : 2;
    g_capture_frame = (long long)frame + frames;
    GpuCaptureBegin(frame + 1, (dir / "passes").string());
    gs::Gs& g = gs::TheGs();
    // The frames' GS stream (replay.bin), for --gs-replay: memory as it is
    // now, the GPU's drawing in it, the registers, then what comes.
    SyncGs();
    g.Finish();
    if (g.on_memory) g.on_memory(0, 16384, false);
    g.BeginRecord(std::fopen((dir / "replay.bin").string().c_str(), "wb"));
    if (std::FILE* f = std::fopen((dir / "trace.txt").string().c_str(), "w")) {
        g.trace_out = f;
        g.trace = true;
        std::fprintf(f, "[gs] ---- frame %llu (a capture)\n", static_cast<unsigned long long>(frame + 1));
    }
    std::fprintf(stderr, "[capture] frame %llu to %s\n", static_cast<unsigned long long>(frame + 1),
                 g_capture_dir.c_str());
}

void FinishCapture(u64 frame) {
    gs::Gs& g = gs::TheGs();
    SyncGs();
    g.EndRecord();
    if (g.trace_out != stderr) {
        g.trace = false;
        std::fclose(g.trace_out);
        g.trace_out = stderr;
    }
    const std::string screen = GpuCaptureScreen(g_capture_dir);
    g.Finish();
    if (g.on_memory) g.on_memory(0, 16384, false);      // the GPU's drawing, back in memory
    if (std::FILE* f = std::fopen((g_capture_dir + "/gsmem.bin").c_str(), "wb")) {
        std::fwrite(g.memory.data(), 1, 4u << 20, f);
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen((g_capture_dir + "/info.txt").c_str(), "w")) {
        std::fprintf(f, "frame %llu\n%s\nresolution setting: %s\n", static_cast<unsigned long long>(frame),
                     screen.c_str(), Setting("resolution", "original").c_str());
        std::fprintf(f, "files: screen.bmp (as drawn, at the internal resolution), screen_1x.bmp (the PS2's "
                        "640x448), passes/ (each target as a pass left it, at 1x), gsmem.bin (GS local memory "
                        "after the frame: engine/tools/gsmem.py), trace.txt (the frame's GS packets and "
                        "primitives), replay.bin (the frames' GS stream: --gs-replay, PS2HOST_REPLAY_GPU, "
                        "PS2HOST_REPLAY_SCALE, PS2HOST_REPLAY_STOP_PRIM)\n");
        std::fclose(f);
    }
    flight::SaveRing(g_capture_dir + "/flight.txt");     // what led up to it, when the ring is on
    SaveRecentHostPictures(g_capture_dir);              // and the pictures the window showed
    std::fprintf(stderr, "[capture] saved %s\n", g_capture_dir.c_str());
    g_capture_frame = -1;
}

void RequestCapture() { g_capture_request = true; }

void FrameDone(u64 frame) {
    FrameTimes(frame);
    MusicBlank();
    timeline::Frame(frame);
    flight::Frame(frame);
    // [ZeroLabs 2026-11-16] Late reads without a wait, once the GS has its
    // thread (LateReadsDeferred): the GS model holds their sync for them.
    gs::TheGs().defer_reads.store(LateReadsDeferred(), std::memory_order_relaxed);
    // PS2HOST_FLIGHT_WATCH=addr,addr,... (hex): each word into the flight
    // ring at every frame (w address value) - a game variable followed
    // through a run, such as the clock a cutscene's camera runs on.
    static const std::vector<u32> watched = [] {
        std::vector<u32> list;
        if (const char* text = std::getenv("PS2HOST_FLIGHT_WATCH")) {
            std::string all = text;
            std::size_t from = 0;
            while (from < all.size()) {
                const std::size_t comma = all.find(',', from);
                const std::string one = all.substr(from, comma == std::string::npos ? std::string::npos : comma - from);
                if (!one.empty()) list.push_back(u32(std::strtoul(one.c_str(), nullptr, 16)));
                if (comma == std::string::npos) break;
                from = comma + 1;
            }
        }
        return list;
    }();
    for (const u32 address : watched)
        if (const u8* word = GuestMemory().Translate(address, 4)) {
            u32 value = 0;
            std::memcpy(&value, word, 4);
            flight::Event('w', address, value);
        }
    SampleFrame(frame);
    Vu::SnapshotFrame(frame);
    // Time passes: unmasked, PATH3 sends what it still holds (in turn with
    // VIF1's, whose state PATH3's is).
    Vif1Run([] {
        if (!g_path3_masked && !g_path3_held.empty()) ReleasePath3(true);
    });
    if (g_until_frame && frame >= g_until_frame && !g_until_reached) {
        g_until_reached = true;
        StopRequested() = true;
        ForEachContext([](lifted::Context& each) { each.budget = -1; });
    }
    const bool dump = !g_frames_dir.empty() && g_frames_written < g_frames_limit && frame >= g_frames_from &&
                      frame % u64(g_frames_every) == 0;
    // Nothing here reads the GS this frame (no picture to the CPU, no dump,
    // no trace): the GS thread ends the frame itself where the frame's
    // packets end - the GPU's frame, the window's picture - and the EE goes
    // straight on (it waited for the GS and the GPU at every frame before).
    // PS2HOST_CAPTURE_FRAME=N: as F12 at frame N (a scripted run's).
    static const long long capture_at = std::getenv("PS2HOST_CAPTURE_FRAME") ? std::atoll(std::getenv("PS2HOST_CAPTURE_FRAME")) : -1;
    if ((long long)frame == capture_at) g_capture_request = true;
    if (g_capture_request.exchange(false) && g_capture_frame < 0 && GpuPrimary()) StartCapture(frame);
    const bool capturing = g_capture_frame >= 0 && (long long)frame == g_capture_frame;
    const bool cpu_reads_gs = dump || (g_dump_frame >= 0 && (long long)frame == g_dump_frame) || g_trace_frame >= 0 ||
                              capturing;
    if (!cpu_reads_gs && GsFrame(frame)) {
        // The window's events first: the controllers' and the keyboard's
        // state as of now goes into the pad block the game reads this frame
        // (taken after it, every press reached the game a frame late).
        if (!PumpWindow()) throw GuestExit{0};          // the user closed the window
        DbcFrame();
        return;
    }
    // What reads the GS from here on - the picture, the GPU's frame, the
    // dumps - sees it with all of the frame's packets taken.
    JoinVif1();
    SyncGs();
    if (capturing) FinishCapture(frame);
    if (g_dump_frame >= 0 && (long long)frame == g_dump_frame) {
        gs::Gs& g = gs::TheGs();
        g.Finish();
        if (g.on_memory) g.on_memory(0, 16384, false);      // the GPU's drawing, back in memory
        const std::string path = (g_frames_dir.empty() ? std::string(".") : g_frames_dir) + "/gsmem_" +
                                 std::to_string(frame) + ".bin";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(g.memory.data(), 1, 4u << 20, f);
            std::fclose(f);
            std::fprintf(stderr, "[gs] local memory after frame %llu written to %s\n",
                         static_cast<unsigned long long>(frame), path.c_str());
        }
    }
    if (g_trace_frame >= 0) {
        // From the end of the frame before to the end of six frames on: the
        // game draws a picture across several.
        if ((long long)frame + 1 == g_trace_frame) gs::TheGs().trace = true;
        else if ((long long)frame == g_trace_frame + 5) gs::TheGs().trace = false;
        if (gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[gs] ---- frame %llu\n", static_cast<unsigned long long>(frame + 1));
    }
    DbcFrame();
    PresentFrame();
    if (WindowClosed()) throw GuestExit{0};             // the user closed the window
    GpuShadowFrame(frame, dump ? g_frames_dir : std::string());
    if (!dump) return;
    char name[64];
    std::snprintf(name, sizeof name, "/frame_%06llu.bmp", static_cast<unsigned long long>(frame));
    if (gs::TheGs().WriteBmp(g_frames_dir + name)) ++g_frames_written;
    // VU1's memories beside the picture, for engine/tools/vudis.py.
    for (const auto& [file, span] : {std::make_pair("/vu1_micro.bin", Vu1().micro), std::make_pair("/vu1_data.bin", Vu1().data)})
        if (FILE* out = std::fopen((g_frames_dir + file).c_str(), "wb")) {
            std::fwrite(span.data(), 1, span.size(), out);
            std::fclose(out);
        }
}

bool Vif1Guessable(u32 address, u32 size) { return size == 4 && address == kGifStat; }

bool Vif1Guess(u32 address, u32* value) {
    if (!Vif1Async() || address != kGifStat || g_guessing_off || !g_gif_shadow.known) return false;
    // --gs-step: no guesses - a wrong one is found when the worker gets to
    // it, at no fixed place; the read waits for the worker instead.
    if (GsStep()) return false;
    // Read again straight away, the game waiting for it to change: it waits
    // for the worker.
    if (g_guessed_last == address) return false;
    g_guessed_last = address;
    const u32 guess = g_gif_shadow.value;
    ++g_guesses;
    Vif1Run([guess] {
        const u32 actual = *Register(kGifStat);
        if (actual == guess) return;
        g_guessing_off = true;
        if (g_wrong.fetch_add(1) < 8)
            std::fprintf(stderr, "[vif1] GIF_STAT guessed 0x%08X, held 0x%08X: no more guesses\n", unsigned(guess),
                         unsigned(actual));
    });
    *value = guess;
    return true;
}

void Vif1Settled(u32 address, u32 value) {
    if (address != kGifStat) return;
    if (g_check_guesses) {
        // What real time would have answered: a guess, or a wait for the worker.
        if (g_gif_shadow.known && g_guessed_last != address) {
            g_guessed_last = address;
            ++g_guesses;
            if (value != g_gif_shadow.value && g_wrong.fetch_add(1) < 32)
                std::fprintf(stderr, "[check] GIF_STAT would have been guessed 0x%08X, holds 0x%08X\n",
                             unsigned(g_gif_shadow.value), unsigned(value));
        } else {
            g_guessed_last = 0;
        }
        g_gif_shadow = {true, value};
        return;
    }
    if (g_guessed_last == address) g_guessed_last = 0;
    GifShadowFromMemory();
}

void Vif1Guesses(u64* guesses, u64* wrong) {
    *guesses = g_guesses.load();
    *wrong = g_wrong.load();
}

void SetCheckGuesses(bool on) { g_check_guesses = on; }

void DmaChannelEnded(u32 channel) {
    SetDStat(d_stat | (1u << channel));
    PostDmac(channel);
}

namespace {
constexpr u32 kGsBusdir = 0x12001040u;
constexpr u32 kVif1Stat = 0x10003C00u;
constexpr u32 kVif1StatFqc = 0x1Fu << 24;
bool g_gs_busdir = false;                   // BUSDIR: the GS sends to the EE
u8 g_readback_qword[16] = {};               // the FIFO's quadword being read
}  // namespace

void InstallGsReadback() {
    Memory& m = GuestMemory();
    // GS to memory with the bus reversed (BUSDIR 1, VIF1_STAT.FDR): besides
    // VIF1's DMA (Walk), a program may read the transfer with the CPU from
    // VIF1's FIFO, a quadword at a time, once VIF1_STAT.FQC says data is
    // there. sceGsExecStoreImage reads the quadwords after a DMA of whole
    // blocks of 8 that way, then the padding (Dirge of Cerberus: with FQC
    // always 0 it gave up after 16M polls, -1, a cutscene stopped for 300
    // frames each time). The FIFO is never empty while the bus is reversed:
    // what is read past the image is zeros.
    m.OnWrite(kGsBusdir, [](u32, u64 value) { g_gs_busdir = (value & 1) != 0; });
    m.OnRead(kVif1Stat, [](u32, u64 stored) {
        if (!g_gs_busdir) return stored;
        return (stored & ~u64(kVif1StatFqc)) | (u64(16) << 24);
    });
    m.OnRead(kVif1Fifo, [](u32, u64 stored) {
        if (!g_gs_busdir) return stored;
        if (g_fifo_rest.size() >= 16) {
            // Read already (late_readback): given without waiting for the GS.
            for (u8& byte : g_readback_qword) {
                byte = g_fifo_rest.front();
                g_fifo_rest.pop_front();
            }
        } else {
            const auto read_from = std::chrono::steady_clock::now();
            JoinVif1("GS readback through VIF1's FIFO");
            SyncGs();
            gs::TheGs().ReadTransfer(g_readback_qword, 16);
            // Flight f: a FIFO read that waited for the GS - the guest
            // function reading, and its microseconds.
            const auto read_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - read_from).count();
            const std::vector<u32>& calls = CurrentCalls();
            flight::Event('f', calls.empty() ? 0u : calls.back(), u32(read_us));
        }
        u64 low = 0;
        std::memcpy(&low, g_readback_qword, 8);
        return low;
    });
    m.OnRead(kVif1Fifo + 8, [](u32, u64 stored) {
        if (!g_gs_busdir) return stored;
        u64 high = 0;
        std::memcpy(&high, g_readback_qword + 8, 8);
        return high;
    });
}

void InstallDevices() {
    Memory& m = GuestMemory();
    for (const Channel& ch : kChannels) {
        if (ch.base == 0x1000B000u || ch.base == 0x1000B400u) continue;     // the IPU's (ipu.cpp)
        const u32 chcr = ch.base, madr = ch.base + kMadr, qwc = ch.base + kQwc;
        m.OnWrite(chcr, [ch, madr, qwc, chcr](u32, u64 value) {
            if (!(value & 0x100)) return;                       // STR not set
            Memory& memory = GuestMemory();
            // The text only when it is logged: a DMA start is thousands a second.
            const std::string key = std::string("dma ") + ch.name;
            const bool traced = gs::TheGs().trace && (ch.base == 0x10009000u || ch.base == 0x1000A000u);
            const bool describe = traced || Noting(key);
            char text[256] = "";
            if (describe)
                std::snprintf(text, sizeof text,
                              "DMA %s started: CHCR=0x%08X MADR=0x%08X QWC=%u TADR=0x%08X (completed at once)",
                              ch.name, unsigned(value), unsigned(memory.Read(madr, 4)),
                              unsigned(memory.Read(qwc, 4)), unsigned(memory.Read(ch.base + kTadr, 4)));
            if (traced) std::fprintf(gs::TheGs().trace_out, "[dma] %s\n", text);
            if (ch.base == 0x10009000u) ++g_vif1_transfers;
            const std::string walked = ch.walked ? Walk(ch, u32(value), describe) : std::string();
            if (describe) Note(key, ch.walked ? std::string(text) + ": " + walked : std::string(text));
            if (g_walk_waiting) return;                         // an MFIFO drain, still started
            *Register(chcr) &= ~0x100u;                         // done
            SetDStat(d_stat | (1u << ch.status_bit));
            PostDmac(ch.status_bit);
        });
    }
    m.OnWrite(kDStat, [](u32, u64 value) {
        const u32 written = u32(value);
        SetDStat((d_stat & ~(written & 0xFFFFu)) ^ (written & 0xFFFF0000u));
    });
    Vif1().on_mask_path3 = [](bool masked) {
        if (gs::TheGs().trace)
            std::fprintf(stderr, "[vif1] MSKPATH3 %d, %zu PATH3 words held\n", int(masked), g_path3_held.size());
        u32* stat = reinterpret_cast<u32*>(GuestMemory().Translate(kGifStat, 4));
        // Unmasking lets PATH3 take its turn: the packet group it is in goes
        // through before a mask can stop it again.
        *stat = masked ? (*stat | kGifStatM3P) : (*stat & ~(kGifStatM3P | kGifStatFqc));
        g_path3_masked = masked;
        if (!masked) ReleasePath3(false);
    };
    Vif1().on_direct = [](u32 word) { GsWord(2, word); };
    Vif1().on_direct_block = [](const u32* words, u32 count, u32 from) {
        if (!g_path2_filter || from == gs::Gs::kNoSource) return GsWords(2, words, count, from);
        static std::vector<u32> copy;
        copy.assign(words, words + count);
        g_path2_filter(copy.data(), count, from);
        GsWords(2, copy.data(), count, from);
    };
    Vif1().on_trace = [](const char* what) {
        if (gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[vif1] %s, %zu PATH3 words held\n", what, g_path3_held.size());
        // FLUSHA waits for PATH3 to finish: unmasked, all it holds goes.
        if (!g_path3_masked) ReleasePath3(true);
    };
    // VU1 behind VIF1; its XGKICKs are GIF PATH1.
    Vif1().vu = &Vu1();
    Vif1().double_buffered = true;
    Vif0().vu = &Vu0();
    // VU0's registers are one set, the EE's macro mode's (each EE context
    // keeps its copy): a microprogram VIF0 starts reads them from the EE
    // that runs and leaves its results there, as vcallms does (host.cpp).
    // Dirge of Cerberus' collision test feeds each triangle to VU0 through
    // VIF0 (MSCNT) and reads the hit with qmfc2: with VU0's own copy only,
    // every ray missed - ladders ended after one rung.
    Vif0().before_run = [] {
        if (lifted::Context* c = RunningContext()) {
            Vu& vu = Vu0();
            std::memcpy(vu.regs.vf, c->vf, sizeof c->vf);
            std::memcpy(vu.regs.vc, c->vc, sizeof c->vc);
            std::memcpy(vu.regs.vacc, c->vacc, sizeof c->vacc);
        }
    };
    Vif0().after_run = [] {
        if (lifted::Context* c = RunningContext()) {
            const Vu& vu = Vu0();
            std::memcpy(c->vf, vu.regs.vf, sizeof c->vf);
            std::memcpy(c->vc, vu.regs.vc, sizeof c->vc);
            std::memcpy(c->vacc, vu.regs.vacc, sizeof c->vacc);
        }
    };
    Vu1().on_kick = [](u64 low, u64 high) { GsQword(1, low, high); };
    Vu1().on_kick_block = [](const u32* words, u32 count) {
        if (g_path1_filter && g_path1_filter(words, count)) return;     // taken by the port (SetPath1Filter)
        // [ZeroLabs 2026-12-14] With the program's source (VifStream::run_source):
        // the vertex hook's GpuVertexHookSource for 3D drawn by VU1.
        const u32 source = Vif1().run_source;
        GsWords(1, words, count, source ? source : gs::Gs::kNoSource);
    };
    // The GS's privileged registers: what is displayed. A 64-bit store reaches
    // both words; each passes the whole register on.
    for (u32 reg : {0x12000000u, 0x12000020u, 0x12000070u, 0x12000080u, 0x12000090u, 0x120000A0u, 0x120000E0u}) {
        for (u32 half : {0u, 4u}) {
            GuestMemory().OnWrite(reg + half, [reg](u32, u64) {
                flight::Event('P', reg & 0xFFFF, u32(GuestMemory().Read(reg, 8)));
                GsPrivileged(reg, GuestMemory().Read(reg, 8));
            });
        }
    }
    // The FIFO takes whole quadwords; the store's last word hands all four over.
    // With VIF1's worker, in turn after what it has (memory.cpp lets the
    // store through without waiting).
    m.OnWrite(kVif1Fifo + 12, [](u32, u64) {
        const u32* fifo = Register(kVif1Fifo);
        const std::array<u32, 4> words{fifo[0], fifo[1], fifo[2], fifo[3]};
        if (Shadowing()) {
            // Commands of a word, as the FIFO's quadwords are here: MSKPATH3's
            // effect followed, the others leaving GIF_STAT be; anything else,
            // and what it leaves is not known.
            GifShadowFromMemory();
            g_guessed_last = 0;
            for (u32 word : words) {
                const u32 cmd = (word >> 24) & 0x7F;
                if (cmd == 0x06) ShadowMask((word >> 15) & 1);
                else if (!(cmd <= 0x05 || cmd == 0x07 || cmd == 0x10 || cmd == 0x11 || cmd == 0x13))
                    g_gif_shadow.known = false;
            }
        }
        Vif1Run([words] {
            for (u32 word : words) Vif1().Word(word);
        });
    });
    // FINISH: set when a FINISH register write is drawn, cleared by writing
    // 1 to CSR bit 1; the GS interrupt (INTC 0) unless IMR masks it (bit 9).
    gs::TheGs().on_finish = [] {
        flight::Event('G');
        if (GsStep()) return GsStepFinish();         // handed over at a fixed place (DeliverGsFinish)
        g_gs_finish = true;
        if (!(GsImr() & (1u << 9))) PostIntc(0);
        else g_gs_finish_held = true;            // raised when IMR lets it (GsPutIMR)
    };
    m.OnWrite(kGsCsr, [](u32, u64 value) {
        if (value & 2) g_gs_finish = g_gs_finish_held = false;
        // RESET (bit 9): the GS's drawing registers as a reset leaves them
        // (PCSX2's GS reset: each 0, PRMODECONT 1); GS memory and the display's
        // registers kept. Sent as A+D writes, in order with the GS's other
        // input. DoC's movie module resets the GS as each movie starts
        // (sceGsResetGraph): its pause screen draws through context 2 with
        // raw 0-640 coordinates - with the menu's XYOFFSET_2 (1792, 1824) left
        // over, it fell off the picture.
        if (value & 0x200) {
            static const u32 kRegisters[] = {0x00, 0x01, 0x02, 0x03, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x14, 0x15, 0x16,
                                             0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x22, 0x34, 0x35, 0x36, 0x37,
                                             0x3B, 0x3D, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
                                             0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x52};
            constexpr u32 kCount = u32(sizeof(kRegisters) / sizeof(kRegisters[0]));
            std::vector<u32> packet;
            packet.reserve(4 * (kCount + 1));
            packet.insert(packet.end(), {kCount, 0x10000000u, 0xE, 0});       // A+D, kCount registers
            for (u32 reg : kRegisters) {
                const u32 data = reg == 0x1A ? 1u : 0u;                          // PRMODECONT: PRIM's own attributes
                packet.insert(packet.end(), {data, 0, reg, 0});
            }
            if (Vif1Async() && !OnVif1Worker()) Vif1Run([packet] { GsWords(2, packet.data(), u32(packet.size())); });
            else GsWords(2, packet.data(), u32(packet.size()));
        }
    });
    m.OnRead(kGsCsr, [](u32, u64 stored) {
        // A handler sees the field of the frame it runs in, however often CSR
        // is read. Elsewhere each read flips it, so a wait for a change ends.
        static u64 flipped = 0;
        flipped ^= 1u << 13;
        const u64 field = InEeInterrupt() ? (EeFrames() & 1) << 13 : flipped;
        // [ZeroLabs 2026-11-16] Read from a routine AnswerFinishIn named:
        // FINISH set at once (its data waits for the GS on its own way).
        bool early = false;
        if (!g_finish_answered_in.empty()) {
            const std::vector<u32>& calls = CurrentCalls();
            if (!calls.empty())
                early = std::find(g_finish_answered_in.begin(), g_finish_answered_in.end(), calls.back()) !=
                        g_finish_answered_in.end();
        }
        const u64 finish = g_gs_finish || early ? 2u : 0u;
        // FLUSH and RESET (bits 8, 9) are written, never read: a game's
        // read-modify-write (DoC's FINISH handler: CSR |= 2) must not reset.
        const u64 written_only = (1u << 8) | (1u << 9);
        return (stored & ~u64((1u << 13) | 2u | written_only)) | field | finish | (1u << 3);   // VSINT pending
    });
    InstallGsReadback();
    m.OnRead(0x1000F000u, [](u32, u64) { return u64(IntcStat()); });     // INTC_STAT
    m.OnWrite(0x1000F000u, [](u32, u64 value) { ClearIntcStat(u32(value) & 0x7FFFu); });
    InstallTimers();
    InstallIpu();
}

}  // namespace ps2host
