#include "ps2host/memory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "ps2host/run.h"
#include "ps2host/vu.h"
#include "ps2rt/generated.h"
#include "ps2rt/lifted.h"

namespace ps2host {

namespace {

// Hooks are indexed by register word: the EE window's words, then the GS's.
constexpr u32 kEeWords = kEeRegisterSize / 4;
constexpr u32 kGsWords = kGsRegisterSize / 4;

// kseg0 and kseg1 addresses, as the physical address they reach.
u32 Physical(u32 address) {
    return (address >= 0x80000000u && address < 0xC0000000u) ? address & 0x1FFFFFFFu : address;
}

int HookIndex(u32 address) {
    if (address - kEeRegisterBase < kEeRegisterSize) return (address - kEeRegisterBase) / 4;
    if (address - kGsRegisterBase < kGsRegisterSize)
        return kEeWords + (address - kGsRegisterBase) / 4;
    return -1;
}

}  // namespace

Memory::Memory()
    : rdram_(kRdramSize), scratchpad_(kScratchpadSize), ee_registers_(kEeRegisterSize),
      vu_memory_(kVuMemorySize), gs_registers_(kGsRegisterSize), iop_ram_(kIopRamSize),
      bios_(kBiosSize),
      read_hooks_(kEeWords + kGsWords), write_hooks_(kEeWords + kGsWords),
      read_counts_(kEeWords + kGsWords), write_counts_(kEeWords + kGsWords) {}

std::map<u32, u64> Memory::RegisterCounts(bool written) const {
    const std::vector<u64>& counts = written ? write_counts_ : read_counts_;
    std::map<u32, u64> seen;
    for (u32 i = 0; i < counts.size(); ++i)
        if (counts[i])
            seen[i < kEeWords ? kEeRegisterBase + 4 * i : kGsRegisterBase + 4 * (i - kEeWords)] = counts[i];
    return seen;
}

u8* Memory::Translate(u32 address, u32 size) {
    // kseg0 (0x80000000) and kseg1 (0xA0000000) see the whole low 512 MB of the
    // physical address space - RDRAM and the device registers alike.
    address = Physical(address);
    const u32 last = address + size - 1;
    // RDRAM and its user-mode mirrors: the top bits select the window, the rest
    // the byte.
    switch (address >> 28) {
        case 0x0: case 0x2: case 0x3: {
            const u32 offset = address & 0x0FFFFFFFu;
            if (offset < kRdramSize && (last & 0x0FFFFFFFu) < kRdramSize)
                return rdram_.data() + offset;
            break;
        }
        default:
            break;
    }
    // The other windows, by the address's top byte (each lies within one):
    // the scratchpad and the device registers are reached a great deal.
    auto in = [&](u32 base, u32 size, std::vector<u8>& bytes) -> u8* {
        return address - base < size && last - base < size ? bytes.data() + (address - base) : nullptr;
    };
    switch (address >> 24) {
        case kScratchpadBase >> 24: return in(kScratchpadBase, kScratchpadSize, scratchpad_);
        case kEeRegisterBase >> 24: return in(kEeRegisterBase, kEeRegisterSize, ee_registers_);
        case kVuMemoryBase >> 24: return in(kVuMemoryBase, kVuMemorySize, vu_memory_);
        case kGsRegisterBase >> 24: return in(kGsRegisterBase, kGsRegisterSize, gs_registers_);
        case 0x1C: case 0x1D: return in(kIopRamBase, kIopRamSize, iop_ram_);
        case 0x1F: return in(kBiosBase, kBiosSize, bios_);
        default: return nullptr;
    }
}

namespace {
/* Registers and memory VIF1's worker changes or reads (vif1_worker.cpp):
   GIF and VIF1 registers and FIFOs, VU1's memories (not VU0's: the EE uses
   them all the time). Not the DMA channels and the DMAC's D_STAT: a transfer
   ends on the EE's thread, the worker running on from a copy of its data.
   Of the GIF's registers only GIF_STAT, the one the worker changes; VIF1's
   only written: VIF1's model keeps its state to itself, and what a read
   finds there is the same with the worker done or not. */
bool Vif1Sees(u32 a, bool write) {
    return (a - 0x10003020u < 4u) || (write && a - 0x10003C00u < 0x400u) || (a - 0x10005000u < 0x2000u) ||
           (a - 0x11008000u < 0x8000u);
}
}  // namespace

u64 Memory::Read(u32 address, u32 size) {
    address = Physical(address);
    // GIF_STAT, while VIF1's worker has work: what it will read once the
    // worker is done, worked out rather than waited for (Vif1Guess).
    const bool status = Vif1Guessable(address, size) && !OnVif1Worker();
    // Counted first: a read Vif1Guess answers is a read the game made too.
    const int index = HookIndex(address & ~3u);
    if (index >= 0 && !OnVif1Worker()) {
        ++read_counts_[index];
        if (++reads_seen_ % kReaderSampleEvery == 0) {
            const std::vector<u32>& calls = CurrentCalls();
            const u32 function = calls.empty() ? 0 : calls.back();
            const u32 caller = calls.size() < 2 ? 0 : calls[calls.size() - 2];
            ++readers_[{address & ~3u, function, caller}];
        }
    }
    if (Vif1Busy() && Vif1Sees(address, false)) {
        u32 guess = 0;
        if (status && Vif1Guess(address, &guess)) return guess;
        JoinVif1("read", address);
    }
    u8* bytes = Translate(address, size);
    if (!bytes) throw MemoryFault{address, false};
    u64 value = 0;
    std::memcpy(&value, bytes, size);        // the EE and the host are both little-endian
    if (index >= 0 && read_hooks_[index]) value = read_hooks_[index](address, value);
    if (status) Vif1Settled(address, u32(value));     // read with the queue run
    return value;
}

void Memory::WatchWrites(const std::vector<u32>& addresses) {
    watched_ = addresses;
    generated::ram_watched = !addresses.empty();     // writes come here to be seen
}

void Memory::Watched(u32 address, u64 value, u32 size) {
    const std::vector<u32>& calls = CurrentCalls();
    const u32 in = calls.empty() ? 0 : calls.back();
    // The callers too, innermost first: the function writing is often a helper.
    char chain[128] = "";
    for (std::size_t i = 1, n = 0; i < calls.size() && i <= 10; ++i)
        n += std::snprintf(chain + n, sizeof chain - n, " < %08X", unsigned(calls[calls.size() - 1 - i]));
    std::fprintf(stderr, "[write] 0x%08X <- 0x%llX (%u bytes) in 0x%08X%s\n", unsigned(address),
                 static_cast<unsigned long long>(value), unsigned(size), unsigned(in), chain);
}

void Memory::Write(u32 address, u64 value, u32 size) {
    address = Physical(address);
    // VIF1's FIFO excepted: a quadword stored there goes to the worker in turn (devices.cpp).
    if (Vif1Busy() && Vif1Sees(address, true) && address - 0x10005000u >= 0x1000u) JoinVif1("write", address);
    // Into VU0's or VU1's instruction memory: their compiled programs are
    // compared with it again (Vu::MicroWritten).
    if (address - 0x11000000u < 0x10000u && ((address >> 14) & 1) == 0) {
        if (address < 0x11008000u) Vu0().MicroWritten();
        else Vu1().MicroWritten();
    }
    if (!watched_.empty())
        for (u32 w : watched_)
            if (w >= address && w < address + size) Watched(address, value, size);
    u8* bytes = Translate(address, size);
    if (!bytes) throw MemoryFault{address, true};
    if (address >= kBiosBase && address - kBiosBase < kBiosSize) return;   // ROM
    std::memcpy(bytes, &value, size);
    // A write wider than a word reaches each register word it covers, in order.
    for (u32 offset = 0; offset < size; offset += 4) {
        const u32 word = (address & ~3u) + offset;
        const int index = HookIndex(word);
        if (index < 0) continue;
        if (!OnVif1Worker()) ++write_counts_[index];
        if (write_hooks_[index]) write_hooks_[index](word, offset ? value >> (8 * offset) : value);
    }
}

namespace {
/* Main RAM, the IOP's and the scratchpad: no hooks, no programs in them. */
bool Plain(u32 physical) {
    return physical < kRdramSize || (physical >= kIopRamBase && physical - kIopRamBase < kIopRamSize) ||
           (physical >= kScratchpadBase && physical - kScratchpadBase < kScratchpadSize);
}
}  // namespace

void Memory::ReadBytes(u32 address, u8* bytes, std::size_t count) {
    if (!count) return;
    if (Plain(Physical(address)) && count <= 0xFFFFFFFFu)
        if (const u8* from = Translate(address, u32(count))) {
            std::memcpy(bytes, from, count);
            return;
        }
    for (std::size_t i = 0; i < count; ++i) bytes[i] = u8(Read(address + u32(i), 1));
}

void Memory::WriteBytes(u32 address, const u8* bytes, std::size_t count) {
    if (!count) return;
    // Not the device registers (their hooks), VU memory (its programs) or ROM.
    const bool plain = Plain(Physical(address));
    if (plain && watched_.empty() && count <= 0xFFFFFFFFu)
        if (u8* to = Translate(address, u32(count))) {
            std::memcpy(to, bytes, count);
            return;
        }
    for (std::size_t i = 0; i < count; ++i) Write(address + u32(i), bytes[i], 1);
}

void Memory::OnRead(u32 address, ReadHook hook) {
    const int index = HookIndex(address & ~3u);
    if (index >= 0) read_hooks_[index] = std::move(hook);
}

void Memory::OnWrite(u32 address, WriteHook hook) {
    const int index = HookIndex(address & ~3u);
    if (index >= 0) write_hooks_[index] = std::move(hook);
}

Memory& GuestMemory() {
    static Memory memory;
    return memory;
}

// Main RAM for the derived code's inline loads and stores (generated.h).
namespace {
const bool g_ram_given = (generated::ram_base = GuestMemory().rdram(),
                          generated::scratchpad_base = GuestMemory().scratchpad(), true);
}  // namespace

}  // namespace ps2host

// What generated and lifted code reads and writes outside main RAM (main RAM
// itself it reaches inline, generated.h), through the devices' hooks.
namespace generated {

u8* ram_base = nullptr;
bool ram_watched = false;
u8* scratchpad_base = nullptr;
u64 ram_elsewhere_counts[16] = {};

namespace {
/* PortRead's and PortWrite's calls by the physical address's top byte, for
   the "slow paths" report (ps2host::SlowPathReport). Only the EE thread runs
   lifted code, so plain counters. */
u64 g_port_reads[256] = {};
u64 g_port_writes[256] = {};

u32 PortRegion(u32 address) {
    if (address - 0x80000000u < 0x40000000u) address &= 0x1FFFFFFFu;
    return address >> 24;
}
}  // namespace

u64 PortRead(u32 address, u32 size, bool is_signed) {
    ++g_port_reads[PortRegion(address)];
    u64 value = ps2host::GuestMemory().Read(address, size);
    if (is_signed && size < 8) {
        const int shift = 64 - 8 * int(size);
        value = u64(s64(value << shift) >> shift);
    }
    return value;
}

void PortWrite(u32 address, u64 value, u32 size) {
    ++g_port_writes[PortRegion(address)];
    ps2host::GuestMemory().Write(address, value, size);
}

}  // namespace generated

namespace ps2host {

namespace {
const char* RegionName(u32 top_byte) {
    switch (top_byte) {
        case 0x00: case 0x01: return "main RAM (off the end)";
        case 0x10: return "EE device registers";
        case 0x11: return "VU memory";
        case 0x12: return "GS registers";
        case 0x1C: case 0x1D: return "IOP RAM";
        case 0x1F: return "BIOS ROM";
        case 0x70: return "scratchpad (edge)";
        default: return "other";
    }
}

const char* WindowName(u32 window) {
    switch (window) {
        case 0x0: return "main RAM (off the end)";
        case 0x1: return "devices (0x1xxxxxxx)";
        case 0x2: case 0x3: return "main RAM, uncached mirror";
        case 0x7: return "scratchpad (edge)";
        case 0x8: case 0x9: return "kseg0 (cached kernel mirror)";
        case 0xA: case 0xB: return "kseg1 (uncached kernel mirror)";
        default: return "other";
    }
}
}  // namespace

/* What fell off a fast path in this run, most first: the COP2 instructions
   Cop2Slow ran, the memory accesses RamPointerElsewhere took, and those
   that went to the devices (PortRead, PortWrite). A large count here is a
   fast path to add; the sampler says what each costs. */
std::string SlowPathReport() {
    std::string out = "slow paths (fast-path misses, most first):\n";
    char line[160];
    std::vector<std::pair<u64, u32>> cop2;
    for (u32 kind = 0; kind < 256; ++kind) {
        const u64 n = lifted::Cop2SlowCount(kind);
        if (n) cop2.push_back({n, kind});
    }
    std::sort(cop2.rbegin(), cop2.rend());
    out += "  Cop2Slow by instruction:\n";
    if (cop2.empty()) out += "    (none)\n";
    for (std::size_t i = 0; i < cop2.size() && i < 12; ++i) {
        std::snprintf(line, sizeof line, "    %-22s x%llu\n", lifted::Cop2KindName(cop2[i].second),
                      (unsigned long long)cop2[i].first);
        out += line;
    }
    out += "  RamPointerElsewhere by address window:\n";
    bool any = false;
    for (u32 window = 0; window < 16; ++window) {
        const u64 n = generated::ram_elsewhere_counts[window];
        if (!n) continue;
        any = true;
        std::snprintf(line, sizeof line, "    0x%Xxxxxxxx %-30s x%llu\n", unsigned(window), WindowName(window),
                      (unsigned long long)n);
        out += line;
    }
    if (!any) out += "    (none)\n";
    auto ports = [&](const char* title, const u64* counts) {
        std::vector<std::pair<u64, u32>> seen;
        for (u32 region = 0; region < 256; ++region)
            if (counts[region]) seen.push_back({counts[region], region});
        std::sort(seen.rbegin(), seen.rend());
        out += title;
        if (seen.empty()) out += "    (none)\n";
        for (std::size_t i = 0; i < seen.size() && i < 8; ++i) {
            std::snprintf(line, sizeof line, "    0x%02Xxxxxxx %-30s x%llu\n", unsigned(seen[i].second),
                          RegionName(seen[i].second), (unsigned long long)seen[i].first);
            out += line;
        }
    };
    ports("  PortRead by region:\n", generated::g_port_reads);
    ports("  PortWrite by region:\n", generated::g_port_writes);
    // The code behind the register reads (sampled, Memory::kReaderSampleEvery).
    std::vector<std::pair<u64, std::tuple<u32, u32, u32>>> readers;
    for (const auto& [key, n] : GuestMemory().RegisterReaders()) readers.push_back({n, key});
    std::sort(readers.rbegin(), readers.rend());
    std::snprintf(line, sizeof line, "  register reads by function (1 in %llu sampled, scaled up):\n",
                  (unsigned long long)Memory::kReaderSampleEvery);
    out += line;
    if (readers.empty()) out += "    (none)\n";
    for (std::size_t i = 0; i < readers.size() && i < 10; ++i) {
        const auto& [address, function, caller] = readers[i].second;
        std::snprintf(line, sizeof line, "    0x%08X read in F_%08X (called from F_%08X)  ~x%llu\n",
                      unsigned(address), unsigned(function), unsigned(caller),
                      (unsigned long long)(readers[i].first * Memory::kReaderSampleEvery));
        out += line;
    }
    return out;
}

}  // namespace ps2host
