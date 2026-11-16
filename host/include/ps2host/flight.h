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
 *       K who|call arg     a thread kernel call: the caller's thread (0xFF an interrupt) << 16 | the
 *                          syscall number (16 bits, negative for i-calls), its first argument
 *       k who|call count   the K event before it came `count` more times (same call, same
 *                          argument; other events may be between): one line for a spin
 *       S sema state       a semaphore: signal raised the count to state; 0x40000000|thread
 *                          given to that waiting thread; WaitSema 0x20000000|count left
 *                          (taken at once), 0x80000000|thread (that thread blocks)
 *       Q ready|susp<<8 st  the scheduler found nothing to run: threads ready, suspended
 *       Z packed waiting_on each frame, every thread: id | state<<8 | suspended<<11 |
 *                          priority<<16 | wakeups<<24
 *       i thread|prio<<16 pc  the IOP ran another thread than it ran last
 *       j thread|wait<<16 obj an IOP thread blocked (wait: iop_vm_internal.h's Wait - 1 sema,
 *                          2 event, 3 sleep, 4 delay, 6 RPC, 7 mailbox; obj the object waited
 *                          on, or for a delay its microseconds)
 *       r thread|wait<<16 obj an IOP thread made ready, out of that wait
 *       c sector count     an IOP module read the disc (count's top bit: a stream read)
 *       t timer|count<<16 comp  an EE timer's compare written (a game's alarm), its count then
 *       s channel offset   a game read the SPU2 stream's position (sceSdBlockTransStatus): bytes in
 *       x function caller  an EE sample (PS2HOST_SAMPLE_FLIGHT=1): the guest function it was in
 *       Y how detail       a picture presented: 1 stale target reloaded, 2 target with a
 *                          field blended, 3 target, 4 from inside a target, 5 software
 *                          picture, 6 no target at the page; 0x80 set: refused/none
 */

#ifndef PS2HOST_FLIGHT_H
#define PS2HOST_FLIGHT_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace ps2host::flight {

bool On();
/* --flight-ring (on in a player's run): the same lines for the last `frames`
   frames only, kept in memory, so what led up to a bug is there when it
   happens. SaveRing writes them (to `path`, or the ring's own file when
   empty): at the run's end and with each F12 capture. No-op with
   PS2HOST_FLIGHT, which records every frame to its file already. */
void StartRing(const std::string& path, std::size_t frames);
bool SaveRing(const std::string& path = std::string());
void Event(char kind, std::uint32_t a = 0, std::uint32_t b = 0);
void Frame(std::uint64_t frame);

}  // namespace ps2host::flight

#endif
