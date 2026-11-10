/*
 * The flight recorder (PS2HOST_FLIGHT=<file>, from frame PS2HOST_FLIGHT_FROM):
 * one run records what a question about it needs, so the question is asked
 * of the file (engine/tools/flight.py), not of another run.
 *
 * Per frame, every guest function's calls in it (the counts Dispatch keeps
 * anyway, their change since the last frame); and, timestamped (ClockNs: the
 * wall clock in real time), the rare events: interrupts raised, DMA
 * channels' ends, RPCs sent and answered, the SPU2's input halves begun, the
 * EE's thread switches. Cheap enough to leave real time as it is - unlike
 * --trace, whose line a call slows the EE many times over.
 *
 * From the EE's thread (the IOP and the SPU2 run on it), but for G, V and W.
 *
 *   F <frame> <ns>                    a frame began
 *   C <function> <calls>              its calls in the frame before (hex address)
 *   E <ns> <kind> <a> <b>             an event (hex a and b):
 *       I cause            an INTC cause raised
 *       D channel          a DMA channel's interrupt raised
 *       R server procedure an RPC call to the IOP
 *       A                  an RPC answer delivered to the EE
 *       H core half        the SPU2's input began a half
 *       T thread           the EE switched to this thread
 *       G                  the GS thread drew a FINISH (from that thread)
 *       V path words       VIF1's worker began a transfer (path 1 VIF1, 2 GIF)
 *       W path             ...and ended it
 *       P register value   the EE wrote a GS display register (PMODE 0, DISPFB1 70, DISPFB2 90...)
 *       X context offset   the GS took an XYOFFSET (context 1 or 2; x | y << 16, in pixels)
 */

#ifndef PS2HOST_FLIGHT_H
#define PS2HOST_FLIGHT_H

#include <cstdint>

namespace ps2host::flight {

bool On();
void Event(char kind, std::uint32_t a = 0, std::uint32_t b = 0);
void Frame(std::uint64_t frame);

}  // namespace ps2host::flight

#endif
