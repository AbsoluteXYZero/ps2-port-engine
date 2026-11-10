"""Questions asked of a flight recording (PS2HOST_FLIGHT, ps2host/flight.h).

    python engine/tools/flight.py rec.txt calls 0x00AB30E8 0x00AABA90 --from 2000 --to 2030
    python engine/tools/flight.py rec.txt events --from 2000 --to 2004 [--kinds IDTRAH]
    python engine/tools/flight.py rec.txt top --from 2000 --to 2100 [--count 25]
    python engine/tools/flight.py rec.txt sum 0x00AB30E8 --from 1400 --to 3200

calls: each frame's calls of the functions named, and the frame's length.
events: the events in order, each as milliseconds into its frame.
top: the functions called most in the frames.
sum: the functions' calls over the frames, in all.
"""

from __future__ import annotations

import argparse
import collections

EVENT_NAMES = {
    "I": "intc",
    "D": "dma",
    "R": "rpc call",
    "A": "rpc answer",
    "H": "spu half",
    "T": "thread",
    "G": "gs finish",
    "V": "worker begins",
    "W": "worker ends",
    "P": "gs display reg",
    "X": "xyoffset",
    "K": "kernel call",
    "k": "kernel call repeated",
    "U": "image transfer done",
    "M": "movie picture",
    "B": "waited for the GPU (why, us)",
    "O": "GPU memory back to the CPU (blocks, why|bp<<8)",
    "S": "semaphore",
    "Q": "nothing picked",
    "Z": "thread state",
    "Y": "present",
}


def read(path: str, first: int, last: int):
    """Frames in [first, last]: {frame: {"ns": start, "calls": {function: n}, "events": [...]}}.
    A frame's C lines come after the next frame's F line (they are written as
    it ends), so they are given back to the frame before."""
    frames: dict[int, dict] = {}
    order: list[int] = []
    current = None
    with open(path, encoding="ascii", errors="replace") as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "F":
                frame = int(parts[1])
                if frame > last + 1:
                    break
                current = frame
                frames[frame] = {"ns": int(parts[2]), "calls": {}, "events": []}
                order.append(frame)
            elif parts[0] == "C" and len(order) >= 2:
                ended = order[-2]                         # the frame these calls ran in
                frames[ended]["calls"][int(parts[1], 16)] = int(parts[2])
            elif parts[0] == "E" and current is not None:
                frames[current]["events"].append((int(parts[1]), parts[2], int(parts[3], 16), int(parts[4], 16)))
    return {f: v for f, v in frames.items() if first <= f <= last}


def frame_ms(frames: dict, frame: int) -> float:
    following = frames.get(frame + 1)
    if not following:
        return 0.0
    return (following["ns"] - frames[frame]["ns"]) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("what", choices=["calls", "events", "top", "sum"])
    parser.add_argument("functions", nargs="*")
    parser.add_argument("--from", dest="first", type=int, default=0)
    parser.add_argument("--to", dest="last", type=int, default=1 << 62)
    parser.add_argument("--kinds", default="IDRAHTGVWPXKkSQUMYBO")
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()
    functions = [int(f, 16) for f in args.functions]
    frames = read(args.recording, args.first, args.last)

    if args.what == "calls":
        header = " ".join("%10s" % ("%08X" % f) for f in functions)
        print("frame      ms " + header)
        for frame in sorted(frames):
            counts = frames[frame]["calls"]
            row = " ".join("%10d" % counts.get(f, 0) for f in functions)
            print("%5d %7.2f %s" % (frame, frame_ms(frames, frame), row))
    elif args.what == "events":
        for frame in sorted(frames):
            start = frames[frame]["ns"]
            print("--- frame %d (%.2f ms)" % (frame, frame_ms(frames, frame)))
            for ns, kind, a, b in frames[frame]["events"]:
                if kind not in args.kinds:
                    continue
                print("  %7.3f ms  %-10s %X %X" % ((ns - start) / 1e6, EVENT_NAMES.get(kind, kind), a, b))
    elif args.what in ("top", "sum"):
        totals: collections.Counter = collections.Counter()
        for frame in frames.values():
            totals.update(frame["calls"])
        if args.what == "sum":
            for f in functions:
                print("%08X %d" % (f, totals.get(f, 0)))
        else:
            for function, count in totals.most_common(args.count):
                print("%08X %d" % (function, count))


if __name__ == "__main__":
    main()
