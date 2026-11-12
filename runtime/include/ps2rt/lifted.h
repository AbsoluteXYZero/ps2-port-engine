/*
 * Support for lifted functions: machine code translated instruction by instruction.
 *
 * A derived function (generated.h) is an expression over its arguments and reads
 * like source. A lifted function is a mechanical translation over an explicit
 * register context: every instruction becomes one statement that does exactly
 * what the R5900 does, branches become gotos, and calls pass the whole context.
 * It is less readable, but every function the interpreter can run can be lifted,
 * whatever its size or control flow, and each one is verified the same way: run
 * against the original machine code, comparing the entire register file and every
 * byte of memory written.
 *
 * The semantics follow engine/ps2decomp/emu.py exactly - the interpreter is the
 * reference both are tested against.
 */

#ifndef PS2RT_LIFTED_H
#define PS2RT_LIFTED_H

#include "ps2rt/generated.h"
#include "ps2rt/types.h"

namespace lifted {

/* The register state a function runs on, and the only state it has. */
struct Context {
    u64 r[32];      /* general registers, low 64 bits */
    u64 rh[32];     /* their upper 64 bits, for lq/sq and the 128-bit MMI ops */
    u64 hi, lo;     /* multiply/divide results */
    u64 hi1, lo1;   /* the second pipeline's, as mult1/div1 use */
    u32 f[32];      /* FPU registers, as raw bit patterns */
    u32 acc;        /* the FPU accumulator, as a bit pattern */
    u32 fcc;        /* the FPU condition flag */
    s64 budget;     /* loop iterations left before the run is abandoned */
    u32 vf[32][4];  /* VU0 vector registers, x y z w, as bit patterns */
    u32 vc[32];     /* VU0 control registers: VI0-VI15, then R (20), I (21), Q (22) */
    u32 vacc[4];    /* VU0 accumulator */
    u32 sa;         /* the shift amount qfsrv uses, in bits */
    /* Set by another thread to get control at this context's next loop head
       (Tick), whatever its budget: the host's blank timer, in real time. */
    u32 attention;
};

/* Thrown, and caught at the entry point, when a run cannot go on: a trap
   instruction, an exhausted loop budget, or a callee that failed. */
struct Abort {
    u32 address;
    u32 reason;     /* 1 trap, 2 budget, 3 callee failed, 4 memory fault, 5 COP2 */
};

/* Calls `target` with the whole context, as a jal or jalr does; returns when the
   callee returns. Defined by whatever hosts the lifted code. */
void Call(Context& c, u32 target);

/* The same, with the link register set first: a jal written as one call. */
inline void Call(Context& c, u32 target, u32 return_address) {
    c.r[31] = return_address;
    Call(c, target);
}

/* Transfers control to `target` for good, as a jump out of the function does:
   it runs until control comes back to `return_address` with the stack pointer at
   or above `entry_sp`, which is when the lifted function itself has returned. */
void TailCall(Context& c, u32 target, u32 return_address, u32 entry_sp);

/* A syscall: the host decides what the service does. */
void Syscall(Context& c);

/* mfc0, a system-control register read. Verification never sets the reader,
   so there every register reads as 0, as in the interpreter (emu.py); the
   host sets it (host.cpp). */
using Cop0Reader = u32 (*)(u32 reg);
inline Cop0Reader g_cop0_reader = nullptr;
inline u32 ReadCop0(u32 reg) {
    if (g_cop0_reader == nullptr) return 0u;
    return g_cop0_reader(reg);
}

/* ei/di, through a hook the same way: nothing under verification, as in the
   interpreter; the host keeps each thread's Status EIE (host.cpp). */
using InterruptSwitch = void (*)(bool enabled);
inline InterruptSwitch g_interrupt_switch = nullptr;
inline void SetInterruptsEnabled(bool enabled) {
    if (g_interrupt_switch == nullptr) return;
    g_interrupt_switch(enabled);
}

/* A word result, sign-extended into its 64-bit register as the EE does. */
inline u64 Sx32(u64 value) { return (u64)(s64)(s32)(u32)value; }

inline u64 Read64(u32 address) { return generated::ReadU64(address); }

/* A loop head reached with the budget spent. Without a hook the run is
   abandoned. A host that sets `loop_head_hook` is called instead: it can zero a
   context's budget to get control at that context's next loop head - to deliver
   an interrupt, say - and throws Abort itself when the run must stop. */
extern void (*loop_head_hook)(Context& c, u32 address);
void BudgetSpent(Context& c, u32 address);

/* At every loop head, so a loop that never ends cannot hang the host - and
   where another thread gets control of it (`attention`). Not by zeroing the
   budget from there: a loop stores its budget every few cycles, and the store
   still in its core's buffer lands after the other thread's zero - Resident
   Evil Outbreak's spin on a flag (0x0018D650) lost nearly every one, and its
   menus' frames waited 20-80 ms for a blank the timer had long delivered.
   The flag is only read here, never written, so it is never lost. */
inline void Tick(Context& c, u32 address) {
    if (--c.budget < 0 || *static_cast<volatile u32*>(&c.attention)) BudgetSpent(c, address);
}

inline void Trap(u32 address) { throw Abort{address, 1}; }

/* 32x32 multiply into HI/LO, as mult/multu/madd do; the caller copies LO to rd. */
void Multiply(u64& hi, u64& lo, u64 a, u64 b, bool is_signed, bool accumulate);
void Divide(u64& hi, u64& lo, u64 a, u64 b, bool is_signed);

/* Single-precision arithmetic is generated.h's (FloatAdd, IntFromFloat, ...),
   shared with the derived code; comparisons use FloatValue. This is the one the
   accumulator needs besides: acc + a * b (or acc - a * b), rounded once. */
u32 FloatMulAdd(u32 acc, u32 a, u32 b, bool subtract);

/* Per-byte 128-bit add and subtract (paddb, psubb). */
void AddBytes(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi, bool subtract);

/* Lane-wise 128-bit MMI operations: each lane of rs (a) and rt (b). */
enum LaneOp { kPmaxw = 1, kPminw, kPsubw, kPadduw, kPaddub, kPabsw, kPaddw, kPaddh,
              /* all ones where rs > rt (signed) or rs == rt; signed halfword max/min */
              kPcgtb, kPcgth, kPcgtw, kPceqb, kPceqh, kPceqw, kPmaxh, kPminh };
void Lanes(int op, u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
/* Lanes and Interleave lane by lane: the model their SSE2 forms are checked against. */
void LanesScalar(int op, u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
void InterleaveScalar(u64& lo, u64& hi, u64 a, u64 b, u32 width);
void ShiftHalfwordsRight(u64& lo, u64& hi, u64 blo, u64 bhi, u32 amount);   /* psrlh */

/* More 128-bit MMI: lane shifts (kind 0 sll, 1 srl, 2 sra), the low-doubleword
   interleave (pextlb/pextlh), ppach, and qfsrv's funnel shift by `sa` bits. */
void ShiftLanes(u64& lo, u64& hi, u64 blo, u64 bhi, u32 width, u32 kind, u32 amount);
/* ShiftLanes lane by lane: the model its SSE2 form is checked against. */
void ShiftLanesScalar(u64& lo, u64& hi, u64 blo, u64 bhi, u32 width, u32 kind, u32 amount);
void Interleave(u64& lo, u64& hi, u64 a, u64 b, u32 width);
void PackHalfwords(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
void PackBytes(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);     /* ppacb */
void FunnelShift(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi, u32 sa);

/* rsqrt.s: fs / sqrt(|ft|), the largest magnitude with fs's sign for a zero root. */
u32 FloatRsqrt(u32 fs, u32 ft);

/* Unaligned loads (they merge into the register's old value) and stores. */
u64 LoadWordLeft(u32 address, u64 old);
u64 LoadWordRight(u32 address, u64 old);
u64 LoadDoubleLeft(u32 address, u64 old);
u64 LoadDoubleRight(u32 address, u64 old);
void StoreLeft(u32 address, u64 value, u32 size);
void StoreRight(u32 address, u64 value, u32 size);

/* VU0 in macro mode (runtime/src/vu0.cpp, mirroring engine/ps2decomp/vu0.py):
   an arithmetic COP2 instruction, and the moves between it and the core.
   Cop2 (below, inline) runs the FMAC operations itself; Cop2Slow every one,
   decoded as it runs. */
void Cop2Slow(Context& c, u32 word, bool flags = true);
/* Cop2Slow's calls by instruction kind (Cop2Kind: special1's funct 0-0x3B,
   special2's index | 0x80), for the host's "slow paths" report. */
u32 Cop2Kind(u32 word);
u64 Cop2SlowCount(u32 kind);
const char* Cop2KindName(u32 kind);
/* PS2RT_EE_ROUND_NEAREST: macro mode left rounding to nearest (vu0.cpp). */
extern const bool kMacroNearest;
/* COP2's FMAC operations (ADD, SUB, MUL, MADD, MSUB, MAX, MINI, with their
   broadcast, Q, I and accumulator forms), decoded once and run as often as
   needed - the VU interpreter keeps them per instruction. Cop2 runs them the
   same way. */
struct FmacOp {
    int op = 0;                     /* the arithmetic (vu0.cpp's Op) */
    int operand = 0;                /* the second operand: 0-3 a lane of ft, 4 Q, 5 I, 6 ft */
    bool to_acc = false;            /* into ACC rather than fd */
    u32 fd = 0, fs = 0, ft = 0, dest = 0;
};
bool DecodeFmac(u32 word, FmacOp* out);
void RunFmac(Context& c, const FmacOp& op);
/* Its result alone, the fields dest names (the rest 0), written nowhere: for
   an operation into VF0, which keeps 0, 0, 0, 1 but whose flags are this
   result's. */
void FmacResult(const Context& c, const FmacOp& op, u32 out[4]);
/* The same, a lane at a time through the arithmetic model (vu_math.h):
   what RunFmac's four lanes at once must equal. */
void RunFmacScalar(Context& c, const FmacOp& op);
void Cop2Move(Context& c, u32 word, u32 rt);
/* vcallms / vcallmsr: VU0 runs the microprogram at `address` (bytes in its
   instruction memory) on the registers macro mode shares with it. Defined by
   whatever hosts the lifted code. */
void Vcallms(Context& c, u32 address);

}  // namespace lifted

#include "ps2rt/vu_math.h"

namespace lifted {

/* An FMAC's form from its word (vu0.cpp's Special1 and AccumulatorForm, the
   same tables): foldable where the word is a constant - the lifted code's
   34,000 COP2 instructions each are - so each compiles to its arithmetic
   alone, not a decode and a call each time it runs (5% of the EE's time in
   a race). */
struct FmacForm {
    int op = 0, operand = 0;
    bool to_acc = false, valid = false;
};

constexpr PS2RT_VU_INLINE FmacForm MakeForm(int op, int operand, bool to_acc) { return FmacForm{op, operand, to_acc, true}; }

constexpr PS2RT_VU_INLINE FmacForm Special1Form(u32 funct) {
    constexpr int kBroadcast[7] = {kAdd, kSub, kMadd, kMsub, kMax_, kMini, kMul};
    if (funct <= 0x1B) return MakeForm(kBroadcast[funct >> 2], int(funct & 3), false);
    switch (funct) {
        case 0x1C: return MakeForm(kMul, 4, false);
        case 0x1D: return MakeForm(kMax_, 5, false);
        case 0x1E: return MakeForm(kMul, 5, false);
        case 0x1F: return MakeForm(kMini, 5, false);
        case 0x20: return MakeForm(kAdd, 4, false);
        case 0x21: return MakeForm(kMadd, 4, false);
        case 0x22: return MakeForm(kAdd, 5, false);
        case 0x23: return MakeForm(kMadd, 5, false);
        case 0x24: return MakeForm(kSub, 4, false);
        case 0x25: return MakeForm(kMsub, 4, false);
        case 0x26: return MakeForm(kSub, 5, false);
        case 0x27: return MakeForm(kMsub, 5, false);
        case 0x28: return MakeForm(kAdd, 6, false);
        case 0x29: return MakeForm(kMadd, 6, false);
        case 0x2A: return MakeForm(kMul, 6, false);
        case 0x2B: return MakeForm(kMax_, 6, false);
        case 0x2C: return MakeForm(kSub, 6, false);
        case 0x2D: return MakeForm(kMsub, 6, false);
        case 0x2F: return MakeForm(kMini, 6, false);
        default: return FmacForm{};
    }
}

constexpr PS2RT_VU_INLINE FmacForm AccumulatorFormOf(u32 index) {
    constexpr int kBroadcast[4] = {kAdd, kSub, kMadd, kMsub};
    if (index <= 0x0F) return MakeForm(kBroadcast[index >> 2], int(index & 3), true);
    if (index >= 0x18 && index <= 0x1B) return MakeForm(kMul, int(index & 3), true);
    switch (index) {
        case 0x1C: return MakeForm(kMul, 4, true);
        case 0x1E: return MakeForm(kMul, 5, true);
        case 0x20: return MakeForm(kAdd, 4, true);
        case 0x21: return MakeForm(kMadd, 4, true);
        case 0x22: return MakeForm(kAdd, 5, true);
        case 0x23: return MakeForm(kMadd, 5, true);
        case 0x24: return MakeForm(kSub, 4, true);
        case 0x25: return MakeForm(kMsub, 4, true);
        case 0x26: return MakeForm(kSub, 5, true);
        case 0x27: return MakeForm(kMsub, 5, true);
        case 0x28: return MakeForm(kAdd, 6, true);
        case 0x29: return MakeForm(kMadd, 6, true);
        case 0x2A: return MakeForm(kMul, 6, true);
        case 0x2C: return MakeForm(kSub, 6, true);
        case 0x2D: return MakeForm(kMsub, 6, true);
        default: return FmacForm{};
    }
}

/* VNOP (0x2F) and VWAITQ (0x3B) of the second function table: Cop2Slow does
   nothing for them (macro mode has no Q to wait for). */
constexpr PS2RT_VU_INLINE bool IsCop2Nothing(u32 word) {
    if ((word & 0x3F) < 0x3C) return false;
    const u32 index = (word & 3) | ((word >> 4) & 0x7C);
    return index == 0x2F || index == 0x3B;
}

constexpr PS2RT_VU_INLINE FmacForm FmacFormOf(u32 word) {
    const u32 funct = word & 0x3F;
    return funct < 0x3C ? Special1Form(funct) : AccumulatorFormOf((word & 3) | ((word >> 4) & 0x7C));
}

/* psubsw: four signed words subtracted, saturating. */
inline u32 SubtractSaturated(u32 a, u32 b) {
    const s64 difference = (s64)(s32)a - (s64)(s32)b;
    if (difference > 0x7FFFFFFFll) return 0x7FFFFFFFu;
    if (difference < -0x80000000ll) return 0x80000000u;
    return (u32)difference;
}
inline void SubtractSaturatedWords(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi) {
    const u32 w0 = SubtractSaturated((u32)alo, (u32)blo);
    const u32 w1 = SubtractSaturated((u32)(alo >> 32), (u32)(blo >> 32));
    const u32 w2 = SubtractSaturated((u32)ahi, (u32)bhi);
    const u32 w3 = SubtractSaturated((u32)(ahi >> 32), (u32)(bhi >> 32));
    lo = (u64)w0 | (u64)w1 << 32;
    hi = (u64)w2 | (u64)w3 << 32;
}

/* paddsw, paddsh: signed lanes added, saturating. */
inline u32 AddSaturated(u32 a, u32 b) {
    const s64 total = (s64)(s32)a + (s64)(s32)b;
    if (total > 0x7FFFFFFFll) return 0x7FFFFFFFu;
    if (total < -0x80000000ll) return 0x80000000u;
    return (u32)total;
}
inline void AddSaturatedWords(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi) {
    const u32 w0 = AddSaturated((u32)alo, (u32)blo);
    const u32 w1 = AddSaturated((u32)(alo >> 32), (u32)(blo >> 32));
    const u32 w2 = AddSaturated((u32)ahi, (u32)bhi);
    const u32 w3 = AddSaturated((u32)(ahi >> 32), (u32)(bhi >> 32));
    lo = (u64)w0 | (u64)w1 << 32;
    hi = (u64)w2 | (u64)w3 << 32;
}
inline u64 AddSaturatedHalves(u64 a, u64 b) {
    u64 out = 0;
    for (int shift = 0; shift < 64; shift += 16) {
        int total = (int)(s16)(a >> shift) + (int)(s16)(b >> shift);
        if (total > 0x7FFF) total = 0x7FFF;
        if (total < -0x8000) total = -0x8000;
        out |= (u64)(std::uint16_t)total << shift;
    }
    return out;
}
inline void AddSaturatedHalfwords(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi) {
    const u64 low = AddSaturatedHalves(alo, blo), high = AddSaturatedHalves(ahi, bhi);
    lo = low;
    hi = high;
}

/* pmultw: words 0 and 2 multiplied, signed; rd the products, LO and HI their
   halves sign-extended, in both pipelines. */
inline void MultiplyWords(u64& out_lo, u64& out_hi, u64& lo, u64& hi, u64& lo1, u64& hi1,
                          u64 alo, u64 ahi, u64 blo, u64 bhi) {
    const s64 first = (s64)(s32)alo * (s64)(s32)blo;
    const s64 second = (s64)(s32)ahi * (s64)(s32)bhi;
    lo = Sx32((u64)first);
    hi = Sx32((u64)first >> 32);
    lo1 = Sx32((u64)second);
    hi1 = Sx32((u64)second >> 32);
    out_lo = (u64)first;
    out_hi = (u64)second;
}

/* pmaddh: eight signed halfword products added to LO and HI's words, in
   pmulth's order; rd takes the sums of the even ones. */
inline void MultiplyAddHalfwords(u64& out_lo, u64& out_hi, u64& lo, u64& hi, u64& lo1, u64& hi1,
                                 u64 alo, u64 ahi, u64 blo, u64 bhi) {
    const u64 a[2] = {alo, ahi}, b[2] = {blo, bhi};
    u32 held[8] = {(u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32),
                   (u32)lo1, (u32)(lo1 >> 32), (u32)hi1, (u32)(hi1 >> 32)};
    for (int i = 0; i < 8; ++i) {
        const s32 x = (s16)(a[i / 4] >> ((i % 4) * 16)), y = (s16)(b[i / 4] >> ((i % 4) * 16));
        held[i] += (u32)(x * y);
    }
    lo = (u64)held[0] | (u64)held[1] << 32;
    hi = (u64)held[2] | (u64)held[3] << 32;
    lo1 = (u64)held[4] | (u64)held[5] << 32;
    hi1 = (u64)held[6] | (u64)held[7] << 32;
    out_lo = (u64)held[0] | (u64)held[2] << 32;
    out_hi = (u64)held[4] | (u64)held[6] << 32;
}

/* pmfhl: LO and HI's words brought together. fmt 0 lw even words, 1 uw odd
   words, 2 slw each HI:LO pair saturated to 32 bits, 3 lh low halfwords, 4 sh
   words saturated to 16 bits. */
inline void MoveFromHiLo(u64& out_lo, u64& out_hi, u64 lo, u64 hi, u64 lo1, u64 hi1, int fmt) {
    const u32 lows[4] = {(u32)lo, (u32)(lo >> 32), (u32)lo1, (u32)(lo1 >> 32)};
    const u32 highs[4] = {(u32)hi, (u32)(hi >> 32), (u32)hi1, (u32)(hi1 >> 32)};
    if (fmt == 0 || fmt == 1) {
        out_lo = (u64)lows[2 * 0 + fmt] | (u64)highs[2 * 0 + fmt] << 32;
        out_hi = (u64)lows[2 * 1 + fmt] | (u64)highs[2 * 1 + fmt] << 32;
        return;
    }
    if (fmt == 2) {
        u64 pair[2];
        for (int i = 0; i < 2; ++i) {
            const s64 value = (s64)((u64)highs[2 * i] << 32 | lows[2 * i]);
            s64 kept = value;
            if (value > 0x7FFFFFFFll) kept = 0x7FFFFFFFll;
            if (value < -0x80000000ll) kept = -0x80000000ll;
            pair[i] = (u64)kept;
        }
        out_lo = pair[0];
        out_hi = pair[1];
        return;
    }
    // .lh and .sh: in each doubleword two of LO's words, then HI's two (PCSX2's
    // PMFHL; the order pmulth leaves its products in, put back). Taken a
    // LO word then a HI word, the halfwords of a 16-bit stream came out of
    // order and half of them saturated (Dirge of Cerberus's music stream).
    const u32 order[8] = {lows[0], lows[1], highs[0], highs[1], lows[2], lows[3], highs[2], highs[3]};
    u64 halves[2] = {0, 0};
    for (int i = 0; i < 8; ++i) {
        s32 value = (s32)order[i];
        if (fmt == 4) {
            if (value > 0x7FFF) value = 0x7FFF;
            if (value < -0x8000) value = -0x8000;
        }
        halves[i / 4] |= (u64)(std::uint16_t)value << (16 * (i % 4));
    }
    out_lo = halves[0];
    out_hi = halves[1];
}

/* pdivbw: four signed words by a signed halfword, LO the quotients and HI the
   remainders; by 0 and at the overflow, what the hardware leaves. */
inline void DivideWordsByHalfword(u64& lo, u64& hi, u64& lo1, u64& hi1, u64 alo, u64 ahi, s16 divisor) {
    const s32 words[4] = {(s32)alo, (s32)(alo >> 32), (s32)ahi, (s32)(ahi >> 32)};
    u32 quotient[4], remainder[4];
    for (int i = 0; i < 4; ++i) {
        const s32 number = words[i];
        if (number == (s32)0x80000000 && divisor == -1) {
            quotient[i] = 0x80000000u;
            remainder[i] = 0;
        } else if (divisor == 0) {
            quotient[i] = number < 0 ? 1u : 0xFFFFFFFFu;
            remainder[i] = (u32)number;
        } else {
            quotient[i] = (u32)(number / divisor);
            remainder[i] = (u32)(number % divisor);
        }
    }
    lo = (u64)quotient[0] | (u64)quotient[1] << 32;
    lo1 = (u64)quotient[2] | (u64)quotient[3] << 32;
    hi = (u64)remainder[0] | (u64)remainder[1] << 32;
    hi1 = (u64)remainder[2] | (u64)remainder[3] << 32;
}

/* Macro mode's flags after an FMAC: MAC's zero (bits 0-3) and sign (bits 4-7)
   for the lanes dest names, bit 3 x to bit 0 w, and Status's zero and sign
   with their sticky bits. Overflow and underflow are not modelled: they read
   0 (the games ported so far test only zero and sign). vu0.py mirrors this. */
inline void MacroFlags(Context& c, const u32 out[4], u32 dest) {
    u32 mac = 0;
    for (int lane = 0; lane < 4; ++lane) {
        if (!(dest & (8u >> lane))) continue;
        const u32 bit = 3 - u32(lane);
        if (!(out[lane] & 0x7F800000u)) mac |= 1u << bit;
        if (out[lane] >> 31) mac |= 0x10u << bit;
    }
    c.vc[17] = mac;
    u32 status = c.vc[16] & 0xFC0u;
    if (mac & 0x0Fu) status |= 0x41u;
    if (mac & 0xF0u) status |= 0x82u;
    c.vc[16] = status;
}

#if PS2RT_VU_SSE
/* An FMAC as Cop2Slow runs it (RunFmac's Lanes: LanesSse<Op>, every lane
   read before any is written; dest's lanes stored), in the same rounding. */
template <int Op>
inline __m128i MacroLanes(__m128i a, __m128i b, __m128i acc) { return LanesSse<Op>(a, b, acc); }

inline void MacroFmac(Context& c, u32 word, FmacForm f, bool flags) {
    const u32 fd = (word >> 6) & 0x1F, fs = (word >> 11) & 0x1F, ft = (word >> 16) & 0x1F;
    const u32 dest = (word >> 21) & 0xF;
    const unsigned saved = _mm_getcsr();
    if (!kMacroNearest) _mm_setcsr((saved & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[fs]));
    __m128i b;
    if (f.operand == 6) b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[ft]));
    else b = _mm_set1_epi32(int(f.operand < 4 ? c.vf[ft][f.operand] : f.operand == 4 ? c.vc[kRegQ] : c.vc[kRegI]));
    const __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vacc));
    __m128i r;
    switch (f.op) {
        case kAdd: r = MacroLanes<kAdd>(a, b, acc); break;
        case kSub: r = MacroLanes<kSub>(a, b, acc); break;
        case kMul: r = MacroLanes<kMul>(a, b, acc); break;
        case kMadd: r = MacroLanes<kMadd>(a, b, acc); break;
        case kMsub: r = MacroLanes<kMsub>(a, b, acc); break;
        case kMax_: r = MacroLanes<kMax_>(a, b, acc); break;
        default: r = MacroLanes<kMini>(a, b, acc); break;
    }
    u32 out[4];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), r);
    if (flags && f.op != kMax_ && f.op != kMini) MacroFlags(c, out, dest);
    u32* to = f.to_acc ? c.vacc : fd ? c.vf[fd] : nullptr;
    if (to)
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) to[lane] = out[lane];
    if (!kMacroNearest) _mm_setcsr(saved);
}
#endif

/* The other COP2 instructions a lifted call site meets most, run here without
   Cop2Slow's decode and its rounding mode set and restored. Each gives what
   Cop2Slow gives, bit for bit (host test Cop2QuickIsCop2Slow):
   - VFTOIn: the product with a power of two is exact in double, and the
     conversion to an integer truncates whatever the rounding mode is.
   - VCLIPw: compares, which do not round.
   - VITOFn: exact while each lane it writes is within 2^24 of zero (a float
     holds 24 bits); a larger one goes to Cop2Slow, whose narrowing rounds
     toward zero.
   - VOPMULA, VOPMSUB: MacroFmac's lanes on the operands turned (fs.yzx,
     ft.zxy), in its rounding mode.
   A function of Dirge of Cerberus' cutscenes (0x002F5B80) has 63 VCLIPs,
   109 VFTOIs, 76 VITOFs and 22 outer products, all through Cop2Slow before.
   False for every other instruction: the caller runs it. */
PS2RT_VU_INLINE bool Cop2Quick(Context& c, u32 word, bool flags) {
    const u32 funct = word & 0x3F;
    const u32 fd = (word >> 6) & 0x1F, fs = (word >> 11) & 0x1F, ft = (word >> 16) & 0x1F;
    const u32 dest = (word >> 21) & 0xF;
    const u32 index = (word & 3) | ((word >> 4) & 0x7C);
    const bool second_table = funct >= 0x3C;
#if PS2RT_VU_SSE
    const bool opmsub = funct == 0x2E;
    const bool opmula = second_table && index == 0x2E;
    if (opmsub || opmula) {
        const unsigned saved = _mm_getcsr();
        if (!kMacroNearest) _mm_setcsr((saved & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
        const __m128i fs_lanes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[fs]));
        const __m128i ft_lanes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[ft]));
        const __m128i a = _mm_shuffle_epi32(fs_lanes, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128i b = _mm_shuffle_epi32(ft_lanes, _MM_SHUFFLE(3, 1, 0, 2));
        const __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vacc));
        __m128i r;
        if (opmsub) r = MacroLanes<kMsub>(a, b, acc);
        else r = MacroLanes<kMul>(a, b, acc);
        if (!kMacroNearest) _mm_setcsr(saved);
        u32 out[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), r);
        out[3] = 0;
        if (flags) MacroFlags(c, out, dest & 0xEu);
        u32* to = nullptr;
        if (opmula) to = c.vacc;
        else if (fd != 0) to = c.vf[fd];
        if (to)
            for (int lane = 0; lane < 3; ++lane)
                if (dest & (8u >> lane)) to[lane] = out[lane];
        return true;
    }
#endif
    if (!second_table) return false;
    constexpr double kScale[4] = {1.0, 16.0, 4096.0, 32768.0};
    const u32* a = c.vf[fs];
    if (index >= 0x14 && index <= 0x17) {                  /* vftoi0/4/12/15 */
        u32 v[4];
        for (int lane = 0; lane < 4; ++lane) v[lane] = FloatToInt(Value(a[lane]) * kScale[index & 3]);
        if (ft != 0)
            for (int lane = 0; lane < 4; ++lane)
                if (dest & (8u >> lane)) c.vf[ft][lane] = v[lane];
        return true;
    }
    if (index >= 0x10 && index <= 0x13) {                  /* vitof0/4/12/15 */
        for (int lane = 0; lane < 4; ++lane) {
            if (!(dest & (8u >> lane))) continue;
            const s32 number = (s32)a[lane];
            if (number > (1 << 24) || number < -(1 << 24)) return false;
        }
        u32 v[4];
        for (int lane = 0; lane < 4; ++lane) v[lane] = Result((double)(s32)a[lane] / kScale[index & 3]);
        if (ft != 0)
            for (int lane = 0; lane < 4; ++lane)
                if (dest & (8u >> lane)) c.vf[ft][lane] = v[lane];
        return true;
    }
    if (index == 0x1F) {                                   /* vclipw */
        if (!flags) return true;
        // |w|: Clean keeps the sign apart, so clearing it first is the same.
        const double w = Value(c.vf[ft][3] & ~kSign);
        u32 judged = 0;
        for (int lane = 0; lane < 3; ++lane) {
            const double value = Value(a[lane]);
            if (value > w) judged |= 1u << (2 * lane);
            if (value < -w) judged |= 2u << (2 * lane);
        }
        c.vc[18] = ((c.vc[18] << 6) | judged) & 0xFFFFFFu;
        return true;
    }
    return false;
}

/* Always inlined, with the decode above: at a lifted call site the word is a
   constant, and only there does the decode fold away (a profile-guided build
   left Cop2 out of line - the decode run every time, 2-3% of the EE). What it
   calls is the compiler's to place. */
PS2RT_VU_INLINE void Cop2(Context& c, u32 word) {
    // VNOP and VWAITQ change nothing: not through Cop2Slow (its rounding
    // mode set and restored, its decode), at a constant word nothing at all.
    // A function of Dirge of Cerberus' cutscenes (0x002F5B80) has 96 VNOPs.
    if (IsCop2Nothing(word)) return;
#if PS2RT_VU_SSE
    const FmacForm f = FmacFormOf(word);
    if (f.valid) {
        MacroFmac(c, word, f, true);
        return;
    }
#endif
    if (Cop2Quick(c, word, true)) return;
    Cop2Slow(c, word, true);
}

/* The same arithmetic for the VU interpreter, which keeps its own flags with
   their pipeline timing: macro mode's stay out of its registers. */
PS2RT_VU_INLINE void VuCop2(Context& c, u32 word) {
    if (IsCop2Nothing(word)) return;
#if PS2RT_VU_SSE
    const FmacForm f = FmacFormOf(word);
    if (f.valid) {
        MacroFmac(c, word, f, false);
        return;
    }
#endif
    if (Cop2Quick(c, word, false)) return;
    Cop2Slow(c, word, false);
}

}  // namespace lifted

#endif  /* PS2RT_LIFTED_H */
