/*
 * The GS (gs.h): GIF packets, registers, image transfers, the display.
 * Drawing is in gs_draw.cpp, local memory's layout in gs_memory.cpp.
 *
 * A GIF tag (GS User's Manual, chapter 7) is a quadword:
 *   bits 0-14 NLOOP, 15 EOP, 46 PRE, 47-57 PRIM, 58-59 FLG, 60-63 NREG,
 *   64-127 REGS (NREG 4-bit register descriptors)
 * FLG 0 PACKED: a quadword per register, in the descriptor's packed format;
 * 1 REGLIST: a 64-bit register value per descriptor, two per quadword;
 * 2 IMAGE (and 3): NLOOP quadwords of image data for HWREG.
 */

#include "ps2host/gs.h"
#include "ps2host/flight.h"
#include "ps2host/profile.h"
#include "ps2host/dma.h"
#include "ps2host/run.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2host {
namespace gs {

namespace {

float AsFloat(u32 bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

u32 Bits(u64 value, int low, int count) { return u32((value >> low) & ((1ull << count) - 1)); }

}  // namespace

std::string Gs::Summary() const {
    char text[160];
    std::snprintf(text, sizeof text, "GIF tags: PATH1 %llu, PATH2 %llu, PATH3 %llu; image %llu quadwords;",
                  static_cast<unsigned long long>(tags_[1]), static_cast<unsigned long long>(tags_[2]),
                  static_cast<unsigned long long>(tags_[3]), static_cast<unsigned long long>(image_qwords_));
    std::string out = text;
    out += " register writes:";
    for (u32 r = 0; r < 256; ++r)
        if (register_writes_[r]) {
            std::snprintf(text, sizeof text, " %02X:%llu", unsigned(r),
                          static_cast<unsigned long long>(register_writes_[r]));
            out += text;
        }
    return out;
}

namespace detail {
Gs* g_the_gs = nullptr;
Gs& MakeGs() {
    static Gs gs;
    g_the_gs = &gs;
    return gs;
}
}  // namespace detail

// ---------------------------------------------------------------- GIF

void Gs::Word(int path, u32 word) {
    Path& p = paths_[path];
    p.pending[p.pending_count++] = word;
    if (p.pending_count < 4) return;
    p.pending_count = 0;
    Qword(path, u64(p.pending[0]) | u64(p.pending[1]) << 32, u64(p.pending[2]) | u64(p.pending[3]) << 32);
}

void Gs::BeginRecord(std::FILE* out) {
    record_ = nullptr;
    if (!out) return;
    std::fwrite("GSRP1", 1, 5, out);
    std::fwrite(memory.data(), 1, 4u << 20, out);
    auto reg = [&](u32 address, u64 value) {
        std::fputc('R', out);
        std::fwrite(&address, 4, 1, out);
        std::fwrite(&value, 8, 1, out);
    };
    for (u32 c = 0; c < 2; ++c) {
        const Context& x = ctx_[c];
        // TEX0 with CLD 1: the CLUT loaded again from where it was.
        reg(0x06 + c, (x.tex0 & ~(7ull << 61)) | 1ull << 61);
        reg(0x08 + c, x.clamp);
        reg(0x14 + c, x.tex1);
        reg(0x18 + c, x.xyoffset);
        reg(0x34 + c, x.miptbp1);
        reg(0x36 + c, x.miptbp2);
        reg(0x40 + c, x.scissor);
        reg(0x42 + c, x.alpha);
        reg(0x47 + c, x.test);
        reg(0x4A + c, x.fba);
        reg(0x4C + c, x.frame);
        reg(0x4E + c, x.zbuf);
    }
    reg(0x1A, prmodecont_);
    reg(0x1B, prmode_);
    reg(0x1C, texclut_);
    reg(0x3B, texa_);
    reg(0x3D, fogcol_);
    reg(0x45, dthe_);
    reg(0x46, colclamp_);
    reg(0x49, pabe_);
    reg(0x50, bitbltbuf_);
    reg(0x51, trxpos_);
    reg(0x52, trxreg_);
    reg(0x0A, u64(fog_) << 56);
    reg(0x00, prim_);                                   // PRIM last: it starts no primitive
    reg(0x01, rgbaq_);
    reg(0x02, st_);
    reg(0x03, uv_);
    auto privileged = [&](u32 offset, u64 value) {
        std::fputc('P', out);
        const u32 address = 0x12000000u + offset;
        std::fwrite(&address, 4, 1, out);
        std::fwrite(&value, 8, 1, out);
    };
    privileged(0x0000, pmode_);
    privileged(0x0070, dispfb_[0]);
    privileged(0x0080, display_[0]);
    privileged(0x0090, dispfb_[1]);
    privileged(0x00A0, display_[1]);
    privileged(0x00E0, bgcolor_);
    record_ = out;
}

void Gs::RecordBlank() {
    if (record_) std::fputc('V', record_);
}

void Gs::EndRecord() {
    if (!record_) return;
    std::fputc('V', record_);
    std::fclose(record_);
    record_ = nullptr;
}

void Gs::Words(int path, const u32* words, u32 count, u32 from) {
    if (record_ && count) {
        std::fputc('W', record_);
        std::fputc(path, record_);
        const u32 bytes = count * 4;
        std::fwrite(&bytes, 4, 1, record_);
        std::fwrite(words, 4, count, record_);
    }
    Path& p = paths_[path];
    for (u32 i = 0; i < count;) {
        if (p.pending_count == 0 && p.loops && p.format >= 2 && count - i >= 4) {     // IMAGE
            const u32 qwords = std::min(p.loops, (count - i) / 4);
            image_qwords_ += qwords;
            TransferBlock(reinterpret_cast<const u8*>(words + i), qwords);
            p.loops -= qwords;
            i += 4 * qwords;
            continue;
        }
        // DMA already supplies complete quadwords. Avoid assembling those
        // through four Word calls; retain that path for fragmented packets.
        // Word's fourth write supplies the diagnostic source address.
        // [ZeroLabs 2026-12-14] PATH1: one source for every word (gs_thread.cpp).
        const u32 step = path == 1 ? 0u : 1u;
        if (p.pending_count == 0 && count - i >= 4) {
            if (from != kNoSource) dma_source_ = from + step * 4 * (i + 3);
            Qword(path, u64(words[i]) | u64(words[i + 1]) << 32,
                  u64(words[i + 2]) | u64(words[i + 3]) << 32);
            i += 4;
            continue;
        }
        if (from != kNoSource) dma_source_ = from + step * 4 * i;
        Word(path, words[i++]);
    }
}

void Gs::Qword(int path, u64 low, u64 high) {
    Path& p = paths_[path];
    if (!p.loops) {
        // A tag.
        p.tag_low = low;
        p.tag_high = high;
        p.loops = Bits(low, 0, 15);
        p.format = Bits(low, 58, 2);
        p.nregs = Bits(low, 60, 4);
        if (!p.nregs) p.nregs = 16;
        p.reg = 0;
        q_ = 1.0f;
        ++tags_[path];
        if (trace)
            std::fprintf(trace_out, "[gs] tag path %d nloop %u eop %u pre %u prim %X flg %u nreg %u regs %016llX\n",
                         path, p.loops, Bits(low, 15, 1), Bits(low, 46, 1), Bits(low, 47, 11), p.format,
                         p.nregs, (unsigned long long)high);
        if (Bits(low, 46, 1) && p.format == 0) WriteRegister(0x00, Bits(low, 47, 11));
        return;
    }
    switch (p.format) {
        case 0:                                         // PACKED
            Packed(u32(p.tag_high >> (4 * p.reg)) & 15, low, high);
            if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
            break;
        case 1:                                         // REGLIST
            for (u64 value : {low, high}) {
                if (!p.loops) break;
                const u32 descriptor = u32(p.tag_high >> (4 * p.reg)) & 15;
                if (descriptor != 0xE && descriptor != 0xF) WriteRegister(descriptor, value);
                if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
            }
            break;
        default:                                        // IMAGE
            ++image_qwords_;
            Transfer(low, high);
            --p.loops;
            break;
    }
}

void Gs::Packed(u32 descriptor, u64 low, u64 high) {
    switch (descriptor) {
        case 0x0: WriteRegister(0x00, low & 0x7FF); break;
        case 0x1: {                                     // RGBA, Q from ST
            rgba_source_ = dma_source_;
            u32 qbits;
            std::memcpy(&qbits, &q_, 4);
            rgbaq_ = Bits(low, 0, 8) | Bits(low, 32, 8) << 8 | u64(Bits(high, 0, 8)) << 16 |
                     u64(Bits(high, 32, 8)) << 24 | u64(qbits) << 32;
            break;
        }
        case 0x2: st_ = low; q_ = AsFloat(u32(high)); break;   // Q waits for the next RGBA
        case 0x3: uv_ = Bits(low, 0, 14) | u64(Bits(low, 32, 14)) << 16; break;
        case 0x4: case 0xC: {                           // XYZF2 / XYZF3
            const u64 value = Bits(low, 0, 16) | u64(Bits(low, 32, 16)) << 16 |
                              u64(Bits(high, 4, 24)) << 32 | u64(Bits(high, 36, 8)) << 56;
            const bool adc = descriptor == 0xC || Bits(high, 47, 1);
            WriteRegister(adc ? 0x0C : 0x04, value);
            break;
        }
        case 0x5: case 0xD: {                           // XYZ2 / XYZ3
            const u64 value = Bits(low, 0, 16) | u64(Bits(low, 32, 16)) << 16 | u64(u32(high)) << 32;
            const bool adc = descriptor == 0xD || Bits(high, 47, 1);
            WriteRegister(adc ? 0x0D : 0x05, value);
            break;
        }
        case 0xA: WriteRegister(0x0A, u64(Bits(high, 36, 8)) << 56); break;  // FOG
        case 0xE: WriteRegister(u32(high & 0xFF), low); break;               // A+D
        case 0xF: break;                                                    // NOP
        default: WriteRegister(descriptor, low); break; // TEX0, CLAMP
    }
}

// ---------------------------------------------------------------- registers

void Gs::WriteRegister(u32 address, u64 value) {
    ++register_writes_[address & 0xFF];
    // [ZeroLabs 2026-11-16] A held read (defer_reads) runs before anything
    // that writes local memory: a vertex (a draw), image data, a TRXDIR.
    const bool writes_memory = address == 0x04 || address == 0x05 || address == 0x0C || address == 0x0D ||
                               address == 0x53 || address == 0x54;
    if (read_pending_ && writes_memory) SyncPendingRead();
    switch (address) {
        case 0x00: prim_ = value; queued_ = 0; strip_ = 0; break;
        case 0x61:                                  // FINISH
            Finish();
            if (on_finish) on_finish();
            break;
        case 0x01: rgbaq_ = value; rgba_source_ = g_dma_source; break;
        case 0x02: st_ = value; break;
        case 0x03: uv_ = value; break;
        case 0x04: case 0x05: case 0x0C: case 0x0D: {
            // A vertex: position from the register, the rest latched.
            // [ZeroLabs 2026-12-13] Kept always (not only for the trace): the
            // vertex hook's source (GpuVertexHookSource). The GS thread's own
            // dma_source_ - g_dma_source is the EE's, already further on when
            // the GS runs apart (the HUD's tags then read the wrong memory).
            xyz_source_ = dma_source_ ? dma_source_ : (trace ? g_dma_source : 0);
            const Context& c = Ctx();
            Vertex v;
            const bool f = address == 0x04 || address == 0x0C;
            v.x = (float(Bits(value, 0, 16)) - float(Bits(c.xyoffset, 0, 16))) / 16.0f;
            // Field mode: a game draws one field half a pixel lower than the
            // other (sceGsSetHalfOffset), for a television to scan between
            // the lines. Shown a field at a time on a progressive screen that
            // shook the picture up and down; drawn on the whole pixel, both
            // fields stand still (PS2HOST_HALF_OFFSET=1 keeps the console's).
            static const bool half_offset = std::getenv("PS2HOST_HALF_OFFSET") != nullptr;
            const u32 ofy = FieldMode() && !half_offset ? Bits(c.xyoffset, 32, 16) & ~15u : Bits(c.xyoffset, 32, 16);
            v.y = (float(Bits(value, 16, 16)) - float(ofy)) / 16.0f;
            v.z = f ? Bits(value, 32, 24) : u32(value >> 32);
            v.fog = f ? u8(value >> 56) : fog_;
            v.r = u8(rgbaq_); v.g = u8(rgbaq_ >> 8); v.b = u8(rgbaq_ >> 16); v.a = u8(rgbaq_ >> 24);
            v.q = AsFloat(u32(rgbaq_ >> 32));
            v.s = AsFloat(u32(st_));
            v.t = AsFloat(u32(st_ >> 32));
            v.u = Bits(uv_, 0, 14);
            v.v = Bits(uv_, 16, 14);
            if (queued_ == 3) {                         // keep the newest two
                queue_[0] = queue_[1];
                queue_[1] = queue_[2];
                queued_ = 2;
            }
            queue_[queued_++] = v;
            Kick(address == 0x04 || address == 0x05);
            break;
        }
        case 0x06: case 0x07:
            ctx_[address - 0x06].tex0 = value;
            LoadClut(value);
            break;
        case 0x08: case 0x09: ctx_[address - 0x08].clamp = value; break;
        case 0x14: case 0x15: ctx_[address - 0x14].tex1 = value; break;
        case 0x34: case 0x35: ctx_[address - 0x34].miptbp1 = value; break;
        case 0x36: case 0x37: ctx_[address - 0x36].miptbp2 = value; break;
        case 0x16: case 0x17: {
            // TEX2: TEX0's format and CLUT fields only.
            u64& tex0 = ctx_[address - 0x16].tex0;
            const u64 mask = (0x3Full << 20) | (0x7FFFFFFull << 37);
            tex0 = (tex0 & ~mask) | (value & mask);
            LoadClut(tex0);
            break;
        }
        case 0x18: case 0x19:
            if (trace && value != ctx_[address - 0x18].xyoffset)
                std::fprintf(trace_out, "[gs] xyoffset_%u (%u, %u)\n", unsigned(address - 0x17),
                             unsigned(value & 0xFFFF) / 16, unsigned((value >> 32) & 0xFFFF) / 16);
            flight::Event('X', address - 0x17, u32(value & 0xFFFF) / 16 | (u32((value >> 32) & 0xFFFF) / 16) << 16);
            ctx_[address - 0x18].xyoffset = value;
            break;
        case 0x1A: prmodecont_ = value; break;
        case 0x1B: prmode_ = value; break;
        case 0x1C: texclut_ = value; break;
        case 0x3B: texa_ = value; break;
        case 0x3D: fogcol_ = value; break;
        case 0x0A: fog_ = u8(value >> 56); break;
        case 0x40: case 0x41: ctx_[address - 0x40].scissor = value; break;
        case 0x42: case 0x43: ctx_[address - 0x42].alpha = value; break;
        case 0x45: dthe_ = value; break;
        case 0x46: colclamp_ = value; break;
        case 0x47: case 0x48: ctx_[address - 0x47].test = value; break;
        case 0x49: pabe_ = value; break;
        case 0x4A: case 0x4B: ctx_[address - 0x4A].fba = value; break;
        case 0x4C: case 0x4D: ctx_[address - 0x4C].frame = value; break;
        case 0x4E: case 0x4F: ctx_[address - 0x4E].zbuf = value; break;
        case 0x50: bitbltbuf_ = value; break;
        case 0x51: trxpos_ = value; break;
        case 0x52: trxreg_ = value; break;
        case 0x53:
            trxdir_ = value & 3;
            trx_x_ = 0;
            trx_y_ = 0;
            trx_active_ = trxdir_ == 0;
            if (trace)
                std::fprintf(trace_out, "[gs] transfer dir %u: src %X/%u psm %02X (%u,%u) -> dst %X/%u psm %02X (%u,%u), %ux%u\n",
                             unsigned(trxdir_), Bits(bitbltbuf_, 0, 14), Bits(bitbltbuf_, 16, 6), Bits(bitbltbuf_, 24, 6),
                             Bits(trxpos_, 0, 11), Bits(trxpos_, 16, 11), Bits(bitbltbuf_, 32, 14), Bits(bitbltbuf_, 48, 6),
                             Bits(bitbltbuf_, 56, 6), Bits(trxpos_, 32, 11), Bits(trxpos_, 48, 11), Bits(trxreg_, 0, 12),
                             Bits(trxreg_, 32, 12));
            if (on_memory) {
                const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
                // [ZeroLabs 2026-12-05] The source first, then the destination.
                // The destination's touch leaves the blocks it writes in part
                // with the GPU, to be patched with the copied pixels when the
                // copy is done (TransferDone); a read touch applies any pending
                // patch at once. With the destination first, a local copy (2)
                // patched the GPU with the destination's OLD pixels and left
                // the new ones on the CPU only: the GPU's old copy came back at
                // the next sync. Dirge of Cerberus (European disc) copies its
                // cleared 448x512 CT24 buffer onto the one shown after a movie;
                // the screen kept the copy before the clear, colored noise for
                // ~5 s (the software GS showed black).
                if (trxdir_ == 1 || trxdir_ == 2)       // out of local memory
                    Touch(Bits(bitbltbuf_, 0, 14), Bits(bitbltbuf_, 16, 6), Bits(bitbltbuf_, 24, 6),
                          Bits(trxpos_, 0, 11), Bits(trxpos_, 16, 11), w, h, false);
                if (trxdir_ == 0 || trxdir_ == 2)       // into it
                    Touch(Bits(bitbltbuf_, 32, 14), Bits(bitbltbuf_, 48, 6), Bits(bitbltbuf_, 56, 6),
                          Bits(trxpos_, 32, 11), Bits(trxpos_, 48, 11), w, h, true);
            }
            if (trxdir_ == 2) {
                LocalToLocal();
                if (on_transfer_done) on_transfer_done();
            }
            break;
        case 0x54: Transfer(value, 0); break;          // HWREG: 64 bits
        default: break;
    }
}

// ---------------------------------------------------------------- transfers

void Gs::Transfer(u64 low, u64 high) {
    u8 bytes[16];
    std::memcpy(bytes, &low, 8);
    std::memcpy(bytes + 8, &high, 8);
    TransferBlock(bytes, 1);
}

void Gs::TransferBlock(const u8* data, u32 qwords) {
    if (!trx_active_) return;
    Finish();                                   // the draws before it land first
    SyncPendingRead();                          // [ZeroLabs 2026-11-16] a held read before what this writes
    uploads_ += qwords;
    const u32 dbp = Bits(bitbltbuf_, 32, 14), dbw = Bits(bitbltbuf_, 48, 6), psm = Bits(bitbltbuf_, 56, 6);
    const u32 dx = Bits(trxpos_, 32, 11), dy = Bits(trxpos_, 48, 11);
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    if (!w || !h) { trx_active_ = false; return; }
    // Up to 16 quadwords' pixels at a time, then written a row's run at a
    // time (WriteRun: one call, not one a pixel).
    constexpr u32 kChunk = 16;
    u32 pixels[32 * kChunk];
    for (u32 q = 0; q < qwords && trx_active_; q += kChunk) {
        const u8* bytes = data + 16 * std::size_t(q);
        const u32 size = 16 * std::min(kChunk, qwords - q);
        u32 n = 0;
        switch (psm) {
            case PSMCT32: case PSMZ32:
                std::memcpy(pixels, bytes, size);       // little-endian words, as the GS takes them
                n = size / 4;
                break;
            case PSMCT24: case PSMZ24:
                // 24-bit pixels run across quadwords: gather bytes.
                for (u32 i = 0; i < size; ++i) {
                    trx_partial_ |= u32(bytes[i]) << (8 * trx_partial_bytes_);
                    if (++trx_partial_bytes_ == 3) { pixels[n++] = trx_partial_; trx_partial_ = 0; trx_partial_bytes_ = 0; }
                }
                break;
            case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S:
                for (u32 i = 0; i < size; i += 2) {
                    std::uint16_t half;
                    std::memcpy(&half, bytes + i, 2);
                    pixels[n++] = half;
                }
                break;
            case PSMT8: case PSMT8H:
                for (u32 i = 0; i < size; ++i) pixels[n++] = bytes[i];
                break;
            case PSMT4: case PSMT4HL: case PSMT4HH:
                for (u32 i = 0; i < size; ++i) { pixels[n++] = bytes[i] & 15; pixels[n++] = bytes[i] >> 4; }
                break;
            default:
                trx_active_ = false;
                break;
        }
        for (u32 i = 0; i < n && trx_active_;) {
            const u32 x = (dx + trx_x_) % 2048, y = (dy + trx_y_) % 2048;
            const u32 run = std::min({n - i, w - trx_x_, 2048 - x});
            memory.WriteRun(dbp, dbw, x, y, psm, pixels + i, run);
            i += run;
            trx_x_ += run;
            if (trx_x_ == w) {
                trx_x_ = 0;
                if (++trx_y_ == h) {
                    trx_active_ = false;
                    if (on_transfer_done) on_transfer_done();
                }
            }
        }
    }
}

void Gs::ReadTransfer(u8* out, u32 bytes) {
    Finish();                                   // the draws before it land first
    SyncPendingRead();                          // a held read: its blocks as the GPU drew them, first
    const u32 sbp = Bits(bitbltbuf_, 0, 14), sbw = Bits(bitbltbuf_, 16, 6), psm = Bits(bitbltbuf_, 24, 6);
    const u32 sx = Bits(trxpos_, 0, 11), sy = Bits(trxpos_, 16, 11);
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    std::memset(out, 0, bytes);
    if (!w || !h || trxdir_ != 1) return;
    // PS2HOST_READBACK_LOG=1: each read-back from GS memory as it starts -
    // what a game takes back to the EE, how large, how often.
    static const bool log_readback = std::getenv("PS2HOST_READBACK_LOG") != nullptr;
    if (log_readback && trx_x_ == 0 && trx_y_ == 0)
        std::fprintf(stderr, "[readback] frame %llu sbp %X sbw %u psm %u x %u y %u w %u h %u (%u bytes asked)\n",
                     (unsigned long long)EeFrames(), sbp, sbw, psm, sx, sy, w, h, bytes);
    DecodeRead(memory, sbp, sbw, psm, sx, sy, w, h, &trx_x_, &trx_y_, out, bytes);
}

// [ZeroLabs 2026-11-16] ReadTransfer's packing, from any copy of local memory
// (the GS thread's late reads unpack theirs from the GPU's blocks).
void Gs::DecodeRead(const Memory& m, u32 sbp, u32 sbw, u32 psm, u32 sx, u32 sy, u32 w, u32 h, u32* tx, u32* ty,
                    u8* out, u32 bytes) {
    std::memset(out, 0, bytes);
    u32 at = 0;
    bool high_nibble = false;
    while (at < bytes && *ty < h) {
        const u32 x = (sx + *tx) % 2048, y = (sy + *ty) % 2048;
        const u32 pixel = m.Read(sbp, sbw, x, y, psm);
        u32 size = 0;
        switch (psm) {
            case PSMCT32: case PSMZ32: size = 4; break;
            case PSMCT24: case PSMZ24: size = 3; break;
            case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: size = 2; break;
            case PSMT8: case PSMT8H: size = 1; break;
            default: break;                     // 4 bits: two pixels a byte
        }
        if (size) {
            for (u32 i = 0; i < size && at < bytes; ++i) out[at++] = u8(pixel >> (8 * i));
        } else {
            out[at] |= u8((pixel & 15) << (high_nibble ? 4 : 0));
            if (high_nibble) ++at;
            high_nibble = !high_nibble;
        }
        if (++*tx == w) {
            *tx = 0;
            ++*ty;
        }
    }
}

// [ZeroLabs 2026-11-16] The held read's on_read, now.
void Gs::SyncPendingRead() const {
    if (!read_pending_) return;
    read_pending_ = false;
    if (on_read) on_read(read_begin_, read_end_, read_cover_.data());
}

bool Gs::TakePendingRead(PendingRead* out) {
    Finish();                                   // the draws before it land first
    if (!read_pending_) return false;
    read_pending_ = false;
    out->begin = read_begin_;
    out->end = read_end_;
    out->cover = std::move(read_cover_);
    out->sbp = Bits(bitbltbuf_, 0, 14);
    out->sbw = Bits(bitbltbuf_, 16, 6);
    out->psm = Bits(bitbltbuf_, 24, 6);
    out->sx = Bits(trxpos_, 0, 11);
    out->sy = Bits(trxpos_, 16, 11);
    out->w = Bits(trxreg_, 0, 12);
    out->h = Bits(trxreg_, 32, 12);
    // Read to its end, as ReadTransfer and ReadRest leave it.
    trx_x_ = 0;
    trx_y_ = out->h;
    return true;
}

std::vector<u8> Gs::ReadRest() {
    std::vector<u8> rest;
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    if (!w || !h || trxdir_ != 1) return rest;
    while (trx_y_ < h) {
        u8 qword[16];
        ReadTransfer(qword, 16);
        rest.insert(rest.end(), qword, qword + 16);
    }
    return rest;
}

void Gs::LocalToLocal() {
    Finish();
    Timed timed(Section::GsUpload);
    ++uploads_;
    const u32 sbp = Bits(bitbltbuf_, 0, 14), sbw = Bits(bitbltbuf_, 16, 6), spsm = Bits(bitbltbuf_, 24, 6);
    const u32 dbp = Bits(bitbltbuf_, 32, 14), dbw = Bits(bitbltbuf_, 48, 6), dpsm = Bits(bitbltbuf_, 56, 6);
    const u32 sx = Bits(trxpos_, 0, 11), sy = Bits(trxpos_, 16, 11);
    const u32 dx = Bits(trxpos_, 32, 11), dy = Bits(trxpos_, 48, 11);
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    std::vector<u32> copy(std::size_t(w) * h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) copy[y * w + x] = memory.Read(sbp, sbw, (sx + x) % 2048, (sy + y) % 2048, spsm);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) memory.Write(dbp, dbw, (dx + x) % 2048, (dy + y) % 2048, dpsm, copy[y * w + x]);
}

// ---------------------------------------------------------------- CLUT

namespace {

u32 From16(u32 c, u64 texa) {
    const u32 r = (c & 31) << 3, g = ((c >> 5) & 31) << 3, b = ((c >> 10) & 31) << 3;
    const u32 a = (c & 0x8000) ? Bits(texa, 32, 8) : ((Bits(texa, 15, 1) && !(c & 0x7FFF)) ? 0 : Bits(texa, 0, 8));
    return r | g << 8 | b << 16 | a << 24;
}

}  // namespace

void Gs::LoadClut(u64 tex0) {
    const u32 psm = Bits(tex0, 20, 6), cld = Bits(tex0, 61, 3);
    if (psm != PSMT8 && psm != PSMT4 && psm != PSMT8H && psm != PSMT4HL && psm != PSMT4HH) return;
    const u32 cbp = Bits(tex0, 37, 14), cpsm = Bits(tex0, 51, 4), csa = Bits(tex0, 56, 5);
    bool load = cld == 1 || cld == 2 || cld == 3;
    if (cld == 4) load = cbp != cbp0_;
    if (cld == 5) load = cbp != cbp1_;
    if (cld == 2 || cld == 4) cbp0_ = cbp;
    if (cld == 3 || cld == 5) cbp1_ = cbp;
    if (!load) return;
    Finish();                                   // the CLUT may have been drawn
    ++clut_loads_;
    if (on_clut_load && on_clut_load(tex0, texa_)) return;
    if (on_memory) on_memory(cbp, cbp + 8, false);
    std::array<u32, 256> loaded = *clut_;
    const bool eight = psm == PSMT8 || psm == PSMT8H;
    const u32 count = eight ? 256 : 16;
    // CSM2 (TEX0 bit 55): the CLUT is one row of a CT16 buffer, entry i at
    // (TEXCLUT COU * 16 + i, COV) in a buffer CBW wide - no swizzle, no CSA.
    const bool csm2 = Bits(tex0, 55, 1);
    const u32 cbw = csm2 ? std::max<u32>(1, Bits(texclut_, 0, 6)) : 1;
    // CSM1 in a 32- or 16-bit CLUT: its 16x16 (or 8x2) entries all lie in
    // the page at CBP, so entry i is at CBP * 256 + the byte Address gives
    // for it at base 0 (Address is linear in the base within a page) - read
    // straight from memory. A game that loads its CLUT before each draw
    // (DoC's shadowed objects, about 1,000 a frame) spent 9% of the GS
    // thread in Memory::Read here.
    const bool direct = !csm2 && (cpsm == PSMCT32 || cpsm == PSMCT16 || cpsm == PSMCT16S);
    if (direct) {
        struct Offsets {
            u32 ct32[2][256], ct16[2][256], ct16s[2][256];     // [eight][entry]
            Offsets() {
                for (int e = 0; e < 2; ++e)
                    for (u32 i = 0; i < 256; ++i) {
                        u32 x = i % 8, y = i / 8;
                        if (e) {
                            const u32 p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
                            x = p % 16;
                            y = p / 16;
                        }
                        u32 nibble = 0;
                        ct32[e][i] = Memory::Address(0, 1, x, y, PSMCT32, &nibble);
                        ct16[e][i] = Memory::Address(0, 1, x, y, PSMCT16, &nibble);
                        ct16s[e][i] = Memory::Address(0, 1, x, y, PSMCT16S, &nibble);
                    }
            }
        };
        static const Offsets offsets;
        const u32* table = cpsm == PSMCT32 ? offsets.ct32[eight] : cpsm == PSMCT16 ? offsets.ct16[eight]
                                                                                  : offsets.ct16s[eight];
        const u8* bytes = memory.data();
        constexpr u32 kMemoryMask = (4u << 20) - 1;
        for (u32 i = 0; i < count; ++i) {
            const u8* p = bytes + ((cbp * 256 + table[i]) & kMemoryMask);
            u32 color;
            if (cpsm == PSMCT32) {
                color = u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24;
            } else {
                color = From16(u32(p[0]) | u32(p[1]) << 8, texa_);
            }
            loaded[eight ? i : (csa * 16 + i) % 256] = color;
        }
    }
    for (u32 i = 0; !direct && i < count; ++i) {
        // CSM1: an 8-bit CLUT is a 16x16 image with index bits 3 and 4 swapped;
        // a 4-bit one an 8x2 image.
        u32 x, y;
        if (csm2) {
            x = Bits(texclut_, 6, 6) * 16 + i;
            y = Bits(texclut_, 12, 10);
        } else if (eight) {
            const u32 p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
            x = p % 16;
            y = p / 16;
        } else {
            x = i % 8;
            y = i / 8;
        }
        const u32 raw = memory.Read(cbp, cbw, x, y, cpsm == 0 ? PSMCT32 : cpsm);
        u32 color;
        if (cpsm == PSMCT32) {
            color = raw;
        } else if (cpsm == PSMCT24) {
            // A 24-bit CLUT (Mister Mosquito's 8-bit textures): its colour,
            // and TEXA's alpha as for a 24-bit texel - as the GPU's load does.
            const u32 rgb = raw & 0xFFFFFF;
            color = rgb | ((Bits(texa_, 15, 1) && !rgb) ? 0 : Bits(texa_, 0, 8)) << 24;
        } else {
            color = From16(raw, texa_);
        }
        loaded[eight || csm2 ? i : (csa * 16 + i) % 256] = color;
    }
    // The same entries again (the same CLUT reloaded): the CLUT kept as it
    // is - a new one is an allocation and a copy, and its readers see no
    // difference.
    if (loaded == *clut_) return;
    clut_ = std::make_shared<std::array<u32, 256>>(loaded);
}

// ---------------------------------------------------------------- display

void Gs::SetPrivileged(u32 address, u64 value) {
    if (record_) {
        std::fputc('P', record_);
        std::fwrite(&address, 4, 1, record_);
        std::fwrite(&value, 8, 1, record_);
    }
    // PS2HOST_DISP_LOG=1: each change of a display buffer (DISPFB1/2), with
    // the frame - when a game stops swapping its buffers.
    static const bool disp_log = std::getenv("PS2HOST_DISP_LOG") != nullptr;
    if (disp_log && ((address & 0xFFFF) == 0x0070 || (address & 0xFFFF) == 0x0090)) {
        const u64 old = dispfb_[(address & 0xFFFF) == 0x0090 ? 1 : 0];
        if (old != value)
            std::fprintf(stderr, "[disp] frame %llu DISPFB%d fbp %X fbw %u psm %u dbx %u dby %u\n",
                         (unsigned long long)EeFrames(), (address & 0xFFFF) == 0x0090 ? 2 : 1,
                         unsigned(Bits(value, 0, 9)), unsigned(Bits(value, 9, 6)), unsigned(Bits(value, 15, 5)),
                         unsigned(Bits(value, 32, 11)), unsigned(Bits(value, 43, 11)));
    }
    // ...and of DISPLAY1/2: where on the screen, how much of the buffer.
    if (disp_log && ((address & 0xFFFF) == 0x0080 || (address & 0xFFFF) == 0x00A0)) {
        static u64 last[2] = {~0ull, ~0ull};
        const int which = (address & 0xFFFF) == 0x00A0 ? 1 : 0;
        if (last[which] != value)
            std::fprintf(stderr, "[disp] frame %llu DISPLAY%d dx %u dy %u magh %u magv %u dw %u dh %u\n",
                         (unsigned long long)EeFrames(), which + 1, unsigned(Bits(value, 0, 12)),
                         unsigned(Bits(value, 12, 11)), unsigned(Bits(value, 23, 4)), unsigned(Bits(value, 27, 2)),
                         unsigned(Bits(value, 32, 12)), unsigned(Bits(value, 44, 11)));
        last[which] = value;
    }
    // PS2HOST_CAPTURE_ON_DISPFB=<fbp hex>: a capture (as F12) the first time
    // the display switches to that page - a transition's frames, wherever
    // real time puts them.
    // (<fbp hex>@<frame>: not before that frame. ...:<1 or 2>: that circuit's
    // DISPFB only - a game showing a page on one circuit long before the
    // other.)
    static const char* const capture_text = std::getenv("PS2HOST_CAPTURE_ON_DISPFB");
    static const long long capture_fbp = capture_text ? std::strtoll(capture_text, nullptr, 16) : -1;
    static const unsigned long long capture_after =
        capture_text && std::strchr(capture_text, '@') ? std::strtoull(std::strchr(capture_text, '@') + 1, nullptr, 10) : 0;
    static const int capture_circuit =
        capture_text && std::strchr(capture_text, ':') ? std::atoi(std::strchr(capture_text, ':') + 1) : 0;
    static bool capture_done = false;
    const bool dispfb1 = (address & 0xFFFF) == 0x0070, dispfb2 = (address & 0xFFFF) == 0x0090;
    const bool circuit_watched = (capture_circuit != 2 && dispfb1) || (capture_circuit != 1 && dispfb2);
    if (capture_fbp >= 0 && !capture_done && circuit_watched &&
        Bits(value, 0, 9) == u64(capture_fbp) && EeFrames() >= capture_after) {
        capture_done = true;
        RequestCapture();
    }
    switch (address & 0xFFFF) {
        case 0x0000: pmode_ = value; break;
        case 0x0020: smode2_ = value; break;
        case 0x0070: dispfb_[0] = value; break;
        case 0x0080: display_[0] = value; break;
        case 0x0090: dispfb_[1] = value; break;
        case 0x00A0: display_[1] = value; break;
        case 0x00E0: bgcolor_ = value; break;
        default: break;
    }
}

void Gs::Touch(u32 bp, u32 bw, u32 psm, u32 x, u32 y, u32 w, u32 h, bool write) const {
    if (!on_memory) return;
    last_transfer = TouchSeen{bp, bw, psm, x, y, w, h, write};
    (void)x;
    // Whole rows of pages: buffers are laid out a page (8 KB, 32 blocks) at a
    // time, rows of FBW pages, 32 to 128 pixels tall by format.
    // T8H, T4HL and T4HH are laid out as CT32 (their bits in its top byte).
    const bool layout32 = psm == PSMCT32 || psm == PSMCT24 || psm == PSMZ32 || psm == PSMZ24 || psm == PSMT8H ||
                          psm == PSMT4HL || psm == PSMT4HH;
    const u32 page_rows = layout32 ? 32 : (psm == PSMT4) ? 128 : 64;
    const u32 pages_wide = std::max(1u, (psm == PSMT8 || psm == PSMT4) ? bw / 2 : bw);
    const u32 rows = (y + h + page_rows - 1) / page_rows;
    const u32 begin = bp, end = bp + rows * pages_wide * 32;
    // Written, which blocks the rectangle covers, whole or in part, a block's
    // pixels at a time (8x8 32-bit, 16x8 16-bit, 16x16 8-bit, 32x16 4-bit):
    // only those in part need what was there (with --gpu, brought back from
    // the GPU, which waits for it). Formats that write part of a pixel
    // (8H, 4HL, 4HH), and a rectangle past the buffer's width, as before.
    u32 cw = 0, ch = 0;
    switch (psm) {
        case PSMCT32: case PSMCT24: case PSMZ32: case PSMZ24: cw = 8; ch = 8; break;
        case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: cw = 16; ch = 8; break;
        case PSMT8: cw = 16; ch = 16; break;
        case PSMT4: cw = 32; ch = 16; break;
        default: break;
    }
    // A width of 0 (Dirge of Cerberus' 16x16 CT24 uploads into blocks the GPU
    // drew, ~2 a frame) addresses as the GS model writes it: the rectangle
    // within a page's width is as wide a buffer's. Before, each such upload
    // brought its blocks back from the GPU, waiting for all queued (6.6 ms).
    const u32 width_pages = std::max(1u, bw);
    const bool covered = write ? bool(on_write) : bool(on_read);
    if (!covered || !cw || x + w > width_pages * 64 || end > 16384 || end <= begin) {
        on_memory(begin, end, write);
        return;
    }
    std::vector<u8> cover(end - begin, 0);
    for (u32 cy = y / ch * ch; cy < y + h; cy += ch)
        for (u32 cx = x / cw * cw; cx < x + w; cx += cw) {
            u32 nibble = 0;
            const u32 block = Memory::Address(bp, bw, cx, cy, psm, &nibble) / 256;
            if (block < begin || block >= end) {        // (not expected: as before)
                on_memory(begin, end, write);
                return;
            }
            // A 24-bit write keeps each pixel's top byte: never a whole block.
            const bool keeps_top = psm == PSMCT24 || psm == PSMZ24;
            const bool whole = !keeps_top && cx >= x && cx + cw <= x + w && cy >= y && cy + ch <= y + h;
            u8& c = cover[block - begin];
            c = std::max<u8>(c, whole ? 2 : 1);
        }
    // Read: only the blocks the rectangle reads come back from the GPU - a
    // 16x16 depth read (Dirge of Cerberus' lens flare test, ~30 a second)
    // brought every block between its first and last row, up to 640 KB.
    if (!write) {
        // [ZeroLabs 2026-11-16] Held for a late read (TakePendingRead).
        // Only a read to the EE (TRXDIR 1): a local copy (2) reads its blocks now.
        if (trxdir_ == 1 && defer_reads.load(std::memory_order_relaxed)) {
            read_pending_ = true;
            read_begin_ = begin;
            read_end_ = end;
            read_cover_ = std::move(cover);
            return;
        }
        on_read(begin, end, cover.data());
        return;
    }
    on_write(begin, end, cover.data());
}

bool Gs::Picture(std::vector<u32>* pixels, u32* width, u32* height) const {
    Finish();
    // The read circuit shown: 2 if enabled, else 1.
    int circuit = Bits(pmode_, 1, 1) ? 1 : Bits(pmode_, 0, 1) ? 0 : -1;
    if (circuit < 0) {
        if (!dispfb_[1] && !dispfb_[0]) return false;
        circuit = dispfb_[1] ? 1 : 0;
    }
    const u64 fb = dispfb_[circuit], disp = display_[circuit];
    const u32 fbp = Bits(fb, 0, 9) * 32, fbw = Bits(fb, 9, 6), psm = Bits(fb, 15, 5);
    const u32 dbx = Bits(fb, 32, 11), dby = Bits(fb, 43, 11);
    const u32 magh = Bits(disp, 23, 4) + 1, magv = Bits(disp, 27, 2) + 1;
    u32 w = (Bits(disp, 32, 12) + 1) / magh, h = (Bits(disp, 44, 11) + 1) / magv;
    if (!w || w > 1024) w = 640;
    if (!h || h > 1024) h = 448;
    if (!fbw) return false;
    const u32 lines = ShownLines(), repeat = h / std::max(lines, 1u);
    Touch(fbp, fbw, psm, dbx, dby, w, lines, false);
    pixels->assign(std::size_t(w) * h, 0);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            u32 c = memory.Read(fbp, fbw, dbx + x, dby + y / std::max(repeat, 1u), psm);
            if (psm == PSMCT16 || psm == PSMCT16S) c = From16(c, 0);
            // RGBA in memory, BGRA in the picture.
            (*pixels)[std::size_t(y) * w + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
        }
    *width = w;
    *height = h;
    return true;
}

u32 Gs::ShownLines() const {
    const int circuit = Bits(pmode_, 1, 1) || (!Bits(pmode_, 0, 1) && dispfb_[1]) ? 1 : 0;
    const u64 disp = display_[circuit];
    u32 h = (Bits(disp, 44, 11) + 1) / (Bits(disp, 27, 2) + 1);
    if (!h || h > 1024) h = 448;
    const bool field = Bits(smode2_, 0, 1) && Bits(smode2_, 1, 1);    // interlaced, FFMD
    return field ? h / 2 : h;
}

bool Gs::FieldMode() const { return Bits(smode2_, 0, 1) && Bits(smode2_, 1, 1); }

bool Gs::WriteBmp(const std::string& path) const {
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!Picture(&pixels, &w, &h)) return false;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const u32 data = w * h * 4, file = 54 + data;
    u8 header[54] = {'B', 'M'};
    auto put32 = [&](int at, u32 v) { std::memcpy(header + at, &v, 4); };
    put32(2, file);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, u32(-s32(h)));                   // negative: top-down rows
    header[26] = 1;
    header[28] = 32;
    put32(34, data);
    std::fwrite(header, 1, 54, f);
    std::fwrite(pixels.data(), 4, pixels.size(), f);
    std::fclose(f);
    return true;
}

}  // namespace gs
}  // namespace ps2host
