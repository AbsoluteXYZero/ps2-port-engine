/*
 * Source DMA transfers, walked at once (dma.h).
 */

#include "ps2host/dma.h"

#include <cstdint>
#include <cstring>

#include "ps2host/memory.h"

namespace ps2host {

std::uint32_t g_dma_source = 0;


namespace {

constexpr std::uint32_t kScratchpad = 0x70000000u;

// A channel's MADR or TADR: bit 31 selects the scratchpad, as a tag's SPR bit does.
std::uint32_t ChannelAddress(std::uint32_t address) {
    if (address & 0x80000000u) return kScratchpad | (address & 0x3FF0u);
    return address;
}

std::uint32_t Address(std::uint64_t tag) {
    const std::uint32_t address = std::uint32_t(tag >> 32) & 0x7FFFFFF0u;
    return (tag >> 63) ? kScratchpad | (address & 0x3FF0u) : address;
}

void Send(std::uint32_t from, std::uint32_t quadwords, DmaOutcome& outcome, const DmaBlockSink& words) {
    Memory& m = GuestMemory();
    from = ChannelAddress(from);
    // Main RAM or the scratchpad, as DMA reads them: one pointer for the lot
    // (a word at a time through Read cost a tenth of a frame). Anything with
    // register hooks goes word by word.
    const std::uint32_t physical = from & 0x1FFFFFFFu;
    const bool plain = physical < 0x10000000u || (from >> 28) == 0x7;
    const std::uint8_t* p = plain && quadwords ? m.Translate(from, 16 * quadwords) : nullptr;
    if (p && reinterpret_cast<std::uintptr_t>(p) % 4 == 0) {
        words(reinterpret_cast<const std::uint32_t*>(p), 4 * quadwords, from);
    } else {
        for (std::uint32_t i = 0; i < 4 * quadwords; ++i) {
            const std::uint32_t value = std::uint32_t(m.Read(from + 4 * i, 4));
            words(&value, 1, from + 4 * i);
        }
    }
    outcome.quadwords += quadwords;
}

}  // namespace

DmaOutcome SendDma(DmaChannelState& ch, const std::function<void(std::uint32_t)>& word,
                   std::uint32_t max_tags, bool tags) {
    return SendDmaBlocks(ch, [&word](const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
        for (std::uint32_t i = 0; i < count; ++i) {
            g_dma_source = from + 4 * i;
            word(words[i]);
        }
    }, max_tags, tags);
}

DmaOutcome SendDmaBlocks(DmaChannelState& ch, const DmaBlockSink& word, std::uint32_t max_tags,
                         bool tags, const DmaRing* ring) {
    DmaOutcome outcome;
    const std::uint32_t mode = (ch.chcr >> 2) & 3;
    // Inside an MFIFO ring, addresses wrap at its end, and only what SPR_FROM
    // has written can be read: a packet can span two of its transfers.
    auto wrap = [ring](std::uint32_t address) {
        if (ring == nullptr) return address;
        return ring->base | (address & ring->mask);
    };
    auto send = [&](std::uint32_t data, std::uint32_t quadwords) {
        const bool in_ring = ring != nullptr && (data & ~ring->mask) == ring->base;
        if (!in_ring) {
            Send(data, quadwords, outcome, word);
            return quadwords;
        }
        const std::uint32_t written = ((ring->write - data) & ring->mask) / 16;
        const std::uint32_t sent = quadwords < written ? quadwords : written;
        const std::uint32_t to_end = (ring->mask + 1 - (data - ring->base)) / 16;
        const std::uint32_t first = sent < to_end ? sent : to_end;
        Send(data, first, outcome, word);
        if (sent > first) Send(ring->base, sent - first, outcome, word);
        return sent;
    };
    // Normal mode, or a chain resumed with QWC still owed: data from MADR first.
    if (ch.qwc) {
        const std::uint32_t owed = ch.qwc;
        const std::uint32_t sent = send(ch.madr, owed);
        ch.madr = ring != nullptr ? wrap(ch.madr + 16 * sent) : ch.madr + 16 * sent;
        ch.qwc = owed - sent;
        if (ch.qwc) {                                   // the writer is behind again
            outcome.waiting = true;
            return outcome;
        }
        if (ring != nullptr) {
            // The tag whose data this ended: CHCR's TAG field holds it.
            const std::uint32_t id = (ch.chcr >> 28) & 7;
            const bool interrupts = ((ch.chcr >> 7) & 1) && (ch.chcr >> 31);
            if (id == 0 || id == 7 || interrupts) {
                outcome.ended = true;
                return outcome;
            }
        }
    }
    if (mode != 1) {
        outcome.ended = true;
        return outcome;
    }
    // TTE: the VIFs take a tag's upper half as VIFcodes; the GIF does not. Sent
    // there, the zeros ahead of a packet misaligned its GIFtag - Resident Evil
    // Outbreak starts PATH3 with TTE set in a scene after a door, its frame's
    // register packet (ZBUF's depth clear among them) was lost, and the scene
    // was drawn against a depth buffer never cleared: black.
    const bool transfer_tags = tags && ((ch.chcr >> 6) & 1), irq_ends = (ch.chcr >> 7) & 1;
    std::uint32_t depth = (ch.chcr >> 4) & 3;       // ASP: call stack depth
    Memory& m = GuestMemory();
    while (outcome.tags < max_tags) {
        if (ring != nullptr && ch.tadr == ring->write) {   // the ring is empty: wait for SPR_FROM
            outcome.waiting = true;
            break;
        }
        const std::uint32_t at = ChannelAddress(ch.tadr);
        const std::uint64_t tag = m.Read(at, 8);
        ++outcome.tags;
        ch.chcr = (ch.chcr & 0xFFFFu) | (std::uint32_t(tag) & 0xFFFF0000u);     // TAG
        if (transfer_tags) {
            const std::uint32_t high[2] = {std::uint32_t(m.Read(at + 8, 4)), std::uint32_t(m.Read(at + 12, 4))};
            word(high, 2, at + 8);
        }
        const std::uint32_t qwc = std::uint32_t(tag) & 0xFFFFu;
        const std::uint32_t id = std::uint32_t(tag >> 28) & 7;
        const std::uint32_t after = wrap(ch.tadr + 16);
        bool end = false;
        std::uint32_t data = after;
        switch (id) {
            case 0: data = Address(tag); end = true; break;                         // refe
            case 1: ch.tadr = wrap(after + 16 * qwc); break;                        // cnt
            case 2: ch.tadr = Address(tag); break;                                  // next
            case 3: case 4: data = Address(tag); ch.tadr = after; break;            // ref, refs
            case 5:                                                                 // call
                if (depth == 0) ch.asr0 = after + 16 * qwc;
                else ch.asr1 = after + 16 * qwc;
                if (depth < 2) ++depth;
                ch.tadr = Address(tag);
                break;
            case 6:                                                                 // ret
                if (depth == 0) end = true;
                else ch.tadr = (--depth == 0) ? ch.asr0 : ch.asr1;
                break;
            case 7: end = true; break;                                              // end
        }
        const std::uint32_t sent = send(data, qwc);
        ch.madr = data == after ? wrap(data + 16 * sent) : data + 16 * sent;
        if (sent < qwc) {                               // the rest when SPR_FROM has written it
            ch.qwc = qwc - sent;
            outcome.waiting = true;
            break;
        }
        if (end || (irq_ends && (tag >> 31) & 1)) {
            outcome.ended = true;
            break;
        }
    }
    ch.chcr = (ch.chcr & ~0x30u) | (depth << 4);
    return outcome;
}

}  // namespace ps2host
