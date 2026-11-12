#!/usr/bin/env python3
"""The performance suite: every kind of scene a game has, played in real time
from recorded sessions, each measured against the pictures the game itself
makes - and, for each, where the time went.

    python engine/tools/perfsuite.py --game games/doc
    python engine/tools/perfsuite.py --game games/doc --only rooftop --repeat 1 --no-sample

The scenes are in the game's port/perf_suite.json:

    {
      "recordings": "build/port/cmake/recordings",
      "flags": ["--gpu", "--window", "--audio"],
      "scenes": [
        {"name": "rooftop cutscene", "kind": "live cutscene",
         "session": "20261112-135331", "from": 1140, "to": 1920}
      ]
    }

A session is a folder the port's recorder wrote (play mode with recording:
input.txt, its memory card, pc_settings.ini, and input.txt.frames - each
frame's real time and game pictures under the virtual clock, where the PC is
never late). That log is the target: the pictures the game makes in a scene
when every frame is on time.

For each session the suite replays it in real time, sound muted (silence is
written; the system mixer is never touched), --repeat times, with the frame
log on. For each scene, from that log against the recorder's:

  - pictures a second, normal play against the recorder;
  - missed pictures: the recorder's minus normal play's. Each puts what the
    game animates 1/60 s further behind what plays in real time (a voice,
    music) - shown as "lag added";
  - the worst 60-frame window, and late blanks (a frame more than 25 ms
    after the one before);
  - OK when normal play misses at most 2% of the recorder's pictures and
    the lag added stays under 45 ms; otherwise MISS.

Then, unless --no-sample, one more replay a scene, sampled over the scene
alone (--sample --sample-from; PS2HOST_SAMPLE_RAW with
engine/tools/hotspots.py for the host's functions): the EE's busy share,
its top host functions, its top guest call chains, and the run's slow-path
report (that one counts from the start of the run).

Everything goes to the output folder too (report.md, each run's log).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TOOLS))
sys.path.insert(0, TOOLS)
from ps2decomp import game as game_config  # noqa: E402
import hotspots  # noqa: E402

FRAME_MS = 1000.0 / 59.94
LATE_MS = 25.0
LAG_LIMIT_MS = 45.0
MISS_LIMIT = 0.02


def read_frames(path: str) -> dict:
    """frame -> (real ms, game pictures), from a frame log (empty if none)."""
    frames = {}
    if not os.path.exists(path):
        return frames
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            frames[int(parts[0])] = (float(parts[1]), int(parts[2]))
    return frames


def nearest(frames: dict, frame: int, direction: int):
    """The frame itself, or the closest one logged in `direction`."""
    for step in range(0, 600):
        found = frames.get(frame + direction * step)
        if found:
            return found
    return None


def rate(frames: dict, first: int, last: int):
    begin = nearest(frames, first, +1)
    end = nearest(frames, last, -1)
    if not begin or not end or end[0] <= begin[0]:
        return None, None
    pictures = end[1] - begin[1]
    seconds = (end[0] - begin[0]) / 1000.0
    return pictures / seconds, pictures


def worst_window(frames: dict, first: int, last: int, width: int = 60):
    worst = None
    for start in range(first, last - width + 1, width):
        pps, _ = rate(frames, start, start + width)
        if pps is not None and (worst is None or pps < worst):
            worst = pps
    return worst


def late_blanks(frames: dict, first: int, last: int) -> int:
    late = 0
    for frame in range(first + 1, last + 1):
        now, before = frames.get(frame), frames.get(frame - 1)
        if now and before and now[0] - before[0] > LATE_MS:
            late += 1
    return late


def prepare(session_dir: str, work: str, exe_dir: str) -> None:
    """A copy of the session to replay from: its card, settings, input."""
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    shutil.copytree(os.path.join(session_dir, "memcard"), os.path.join(work, "memcard"))
    for name in os.listdir(session_dir):
        if name == "pc_settings.ini" or name.startswith("input.txt"):
            shutil.copy(os.path.join(session_dir, name), work)
    # The GPU's pipelines, as the player's build has them (no compiling mid-scene).
    for name in ("gpu_pipelines.txt", "gpu_pipeline_cache.bin"):
        source = os.path.join(exe_dir, name)
        if os.path.exists(source):
            shutil.copy(source, work)


def replay(game, exe: str, flags: list, work: str, until: int, extra: list, env_extra: dict,
           log_name: str) -> int:
    # Absolute: the run starts in the game's folder, the paths may be relative
    # to where the suite was started.
    elf = os.path.abspath(game.path(os.path.join(game.extracted, game.executable)))
    disc = os.path.abspath(game.path(game.iso)) if game.iso else ""
    command = [os.path.abspath(exe), elf]
    if disc and os.path.exists(disc):
        command += ["--disc", disc]
    command += flags + ["--memcard", os.path.join(work, "memcard"),
                        "--replay-input", os.path.join(work, "input.txt"),
                        "--until-frame", str(until), "--timeout", str(until // 30 + 300)] + extra
    env = dict(os.environ)
    env["PS2HOST_AUDIO_MUTE"] = "1"
    env.update(env_extra)
    with open(os.path.join(work, log_name), "w", encoding="utf-8", errors="replace") as log:
        result = subprocess.run(command, cwd=os.path.abspath(game.directory), env=env, stdout=log,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, timeout=until / 30 + 600)
    return result.returncode


def section(text: str, title: str, lines: int) -> list:
    out = []
    taking = False
    for line in text.splitlines():
        if line.startswith(title):
            taking = True
            continue
        if taking:
            if not line.startswith(" "):
                break
            out.append(line)
            if len(out) >= lines:
                break
    return out


def guest_chains(path: str, top: int) -> list:
    """The guest call chains most sampled (<raw>.guest: each sample's stack,
    innermost first), as text lines with their share of the samples that
    had one."""
    if not os.path.exists(path):
        return []
    chains = collections.Counter()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stack = [a for a in line.split() if a != "00000000"][:6]
            if stack:
                chains[" < ".join("F_" + a for a in stack)] += 1
    total = sum(chains.values())
    return ["%5.1f%%  %s" % (100.0 * n / total, chain) for chain, n in chains.most_common(top)]


def host_profile(exe: str, raw: str, top: int):
    """(busy share, [(share, function)]) from a raw sample file."""
    base = hotspots.image_base(exe)
    samples = hotspots.read_samples(raw, base)
    if not samples:
        return None, []
    leaves = sorted({s[0] for s in samples if s and s[0]})
    names = hotspots.symbolize(exe, leaves, inline=False)
    counts = collections.Counter()
    idle = 0
    for stack in samples:
        leaf = stack[0] if stack else 0
        if not leaf:
            idle += 1
            continue
        frames = names.get(leaf) or [("??", "", 0)]
        counts[frames[0][0]] += 1
    total = len(samples)
    busy = 1.0 - idle / total
    return busy, [(100.0 * n / total, name) for name, n in counts.most_common(top)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    game_config.add_argument(parser)
    parser.add_argument("--exe", help="the port's executable (default: the one port.py builds)")
    parser.add_argument("--suite", help="the scene file (default: port/perf_suite.json)")
    parser.add_argument("--only", help="only scenes whose name holds this text")
    parser.add_argument("--repeat", type=int, default=2, help="timing replays of each session")
    parser.add_argument("--no-sample", action="store_true", help="timing only, no sampled replays")
    parser.add_argument("--sample-us", type=int, default=500, help="the sampler's interval")
    parser.add_argument("--out", help="the output folder (default: <build>/perf/<date-time>)")
    args = parser.parse_args(argv)
    game = game_config.from_args(args)

    suite_path = args.suite or game.path(os.path.join("port", "perf_suite.json"))
    with open(suite_path, encoding="utf-8") as handle:
        suite = json.load(handle)
    exe = args.exe or game.path(os.path.join(game.build, "port", "cmake", os.path.basename(
        os.path.normpath(game.directory)) + ".exe"))
    exe_dir = os.path.dirname(exe)
    recordings = os.path.abspath(game.path(suite["recordings"]))
    flags = suite.get("flags", [])
    scenes = [s for s in suite["scenes"] if not args.only or args.only.lower() in s["name"].lower()]
    if not scenes:
        sys.exit("perfsuite: no scene matches")
    out = os.path.abspath(args.out or game.path(os.path.join(game.build, "perf", time.strftime("%Y%m%d-%H%M%S"))))
    os.makedirs(out, exist_ok=True)
    print("perfsuite: %d scenes, %s; output in %s" % (len(scenes), os.path.basename(exe), out), flush=True)
    # The executable and its symbols kept with the samples: they are resolved
    # with this copy, so a rebuild meanwhile cannot give them a wrong name
    # (addresses from one build looked up in another name other functions).
    symbols_exe = os.path.join(out, "sampled.exe")
    shutil.copy(exe, symbols_exe)
    pdb = os.path.splitext(exe)[0] + ".pdb"
    if os.path.exists(pdb):
        shutil.copy(pdb, os.path.join(out, os.path.splitext(os.path.basename(exe))[0] + ".pdb"))

    # Timing: each session replayed to its last scene's end, --repeat times.
    sessions = collections.OrderedDict()
    for scene in scenes:
        sessions.setdefault(scene["session"], []).append(scene)
    measured = {}          # (scene name, repeat) -> metrics
    for session, its_scenes in sessions.items():
        session_dir = os.path.join(recordings, session)
        target = read_frames(os.path.join(session_dir, "input.txt.frames"))
        until = max(s["to"] for s in its_scenes) + 10
        for k in range(args.repeat):
            work = os.path.join(out, "%s_time%d" % (session, k + 1))
            prepare(session_dir, work, exe_dir)
            started = time.time()
            code = replay(game, exe, flags, work, until, [],
                          {"PS2HOST_FRAME_LOG": os.path.join(work, "frames.log"),
                           # Shown (presents and vsync as in play), never taking the focus.
                           "PS2HOST_WINDOW_START": "background"}, "run.log")
            print("  session %s, timing run %d: %.0f s (exit %d)" % (session, k + 1, time.time() - started, code),
                  flush=True)
            played = read_frames(os.path.join(work, "frames.log"))
            for scene in its_scenes:
                first, last = scene["from"], scene["to"]
                want_pps, want_pictures = rate(target, first, last)
                got_pps, got_pictures = rate(played, first, last)
                if want_pictures is None or got_pictures is None:
                    measured[(scene["name"], k)] = None
                    continue
                missed = max(0, want_pictures - got_pictures)
                lag = missed * FRAME_MS
                ok = missed <= MISS_LIMIT * max(1, want_pictures) and lag < LAG_LIMIT_MS
                measured[(scene["name"], k)] = {
                    "want": want_pps, "got": got_pps, "missed": missed, "lag": lag,
                    "worst": worst_window(played, first, last), "late": late_blanks(played, first, last),
                    "ok": ok,
                }

    # Where the time went: one sampled replay a scene.
    profiles = {}
    if not args.no_sample:
        for scene in scenes:
            session_dir = os.path.join(recordings, scene["session"])
            work = os.path.join(out, "%s_sample_%d" % (scene["session"], scene["from"]))
            prepare(session_dir, work, exe_dir)
            raw = os.path.join(work, "samples.txt")
            started = time.time()
            replay(game, exe, flags, work, scene["to"], ["--sample", "--sample-from", str(scene["from"])],
                   {"PS2HOST_SAMPLE_RAW": raw, "PS2HOST_SAMPLE_US": str(args.sample_us),
                    # Where the EE's time goes: the window may stay minimized.
                    "PS2HOST_WINDOW_START": "minimized"}, "run.log")
            print("  scene %s, sampled run: %.0f s" % (scene["name"], time.time() - started), flush=True)
            with open(os.path.join(work, "run.log"), encoding="utf-8", errors="replace") as handle:
                log = handle.read()
            busy, host_top = host_profile(symbols_exe, raw, 12) if os.path.exists(raw) else (None, [])
            chains = guest_chains(raw + ".guest", 8)
            slow = section(log, "slow paths", 40)
            profiles[scene["name"]] = {"busy": busy, "host": host_top, "chains": chains, "slow": slow}

    # The report.
    lines = ["# Performance suite: %s" % game.name, "",
             "Executable: %s, %s" % (os.path.basename(exe), time.strftime("%Y-%m-%d %H:%M")), "",
             "| scene | kind | frames | recorder pps | normal pps | missed | lag added | worst 60f | late | |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for scene in scenes:
        for k in range(args.repeat):
            m = measured.get((scene["name"], k))
            label = scene["name"] + ("" if args.repeat == 1 else " (run %d)" % (k + 1))
            if not m:
                lines.append("| %s | %s | %d-%d | | | | | | | no data |" % (label, scene.get("kind", ""),
                                                                         scene["from"], scene["to"]))
                continue
            lines.append("| %s | %s | %d-%d | %.1f | %.1f | %d | %.0f ms | %.0f | %d | %s |" % (
                label, scene.get("kind", ""), scene["from"], scene["to"], m["want"], m["got"], m["missed"],
                m["lag"], m["worst"] or 0, m["late"], "OK" if m["ok"] else "MISS"))
    for scene in scenes:
        p = profiles.get(scene["name"])
        if not p:
            continue
        lines += ["", "## %s (frames %d-%d)" % (scene["name"], scene["from"], scene["to"])]
        if p["busy"] is not None:
            lines.append("EE thread busy %.0f%% of the time (the rest waiting)." % (100 * p["busy"]))
        lines += ["", "Host functions (self, share of all samples):", "```"]
        lines += ["%6.2f%%  %s" % (share, hotspots.short(name, 100)) for share, name in p["host"]]
        lines += ["```", "", "Guest call chains (innermost first):", "```"] + [c.strip() for c in p["chains"]]
        lines += ["```", "", "Slow paths (counted from the run's start):", "```"] + p["slow"] + ["```"]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(report)
    print(report)
    misses = sum(1 for m in measured.values() if m and not m["ok"])
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
