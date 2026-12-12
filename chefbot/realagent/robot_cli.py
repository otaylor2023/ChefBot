#!/usr/bin/env python3
"""./robot: the real robot, for the agent (standard library only; the harness answers).

  ./robot skills                       the skills: name, what each does, its arguments
  ./robot skill NAME ['{"arg": ...}'] [--start-at PLACE | --no-start-at] [--keep-arm] [--speed slow|medium|normal (default normal)] [--ready]
                                       run a skill (a skill whose manifest names a start place drives there first,
                                       the arm to ready before it drives; --keep-arm: the arm keeps its pose instead)
  ./robot run PROGRAM.py ['{"arg": ...}'] [--arm-only] [--speed S]
                                       run your own program: run(robot, **args) on the chefbot-v1 API (docs/robot_api.md);
                                       `import cookkit` works (the cooking kit), and other .py files beside it
  ./robot go PLACE [--keep-arm]        drive the base to a place on the kitchen map, the arm tucked first and left
                                       tucked (--keep-arm: the arm doesn't move at all, it rides along as it is)
  ./robot places                       the map's places
  ./robot ready                        the arm tucked (its ready pose, folded up over the base)
  ./robot look                         the wrist and pole cameras' frames (files to view; nothing moves)
  ./robot point JOB CAMERA U V [U V ...] [-r PIXELS]
                                       the 3D point at pixel (u, v) of a look's frame (JOB: the look's job number):
                                       root_xyz_m (from the arm's base: forward, left, up; good until the base moves)
                                       and odom_xyz_m (that job's odom; each job's odom starts anew)
  ./robot stop                         stop the running job now (the robot holds where it is)
  ./robot status                       the running job, the last ones, open reviews
  ./robot wait [JOB] [--timeout S]     block until the job ends or asks for a review (nothing running: until a
                                       timer is up or something else comes in)
  ./robot timer NAME MINUTES ["note"]  a kitchen timer: when it's up you're told (and woken if your turn has ended)
  ./robot timer NAME off               cancel it
  ./robot timers                       the clock, the timers left, the running job
  ./robot logs JOB [-n N]              the job's console and its skill log (last N lines)
  ./robot review ID ACTION [--offset DX DY | --camera CAMERA --pixel U V]   answer a skill review
  ./robot done "summary"               the task is finished (or can't be): ends the run

One job at a time. Jobs run in the background: a new command returns at once with its job number, and what happens
next (a job ended, a skill asks for a review, a timer is up) appears at the top of every ./robot output and wakes you
after a turn. The first line of every output is the clock: the time, the run's time used and left, your timers.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

IPC = Path(__file__).resolve().parent / ".robot" / "ipc"
QUICK = {"skills", "places", "status", "logs", "review", "done", "reply", "stop", "hold", "notices", "point", "timer", "timers"}


def call(req: dict, timeout: float) -> dict:
    rid = uuid.uuid4().hex[:12]
    tmp = IPC / f".req_{rid}.json"
    tmp.write_text(json.dumps(req))
    tmp.rename(IPC / f"req_{rid}.json")
    resp = IPC / f"resp_{rid}.json"
    t_end = time.time() + timeout
    while time.time() < t_end:
        if resp.exists():
            out = json.loads(resp.read_text())
            resp.unlink()
            return out
        time.sleep(0.15)
    return {"error": f"no answer in {timeout:.0f} s (is the harness running?)"}


def parse(argv: list[str]) -> dict:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        sys.exit(0)
    cmd, rest = argv[0], argv[1:]
    req: dict = {"cmd": cmd, "pos": [], "flags": {}}
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--offset":
            req["flags"]["offset"] = [float(rest[i + 1]), float(rest[i + 2])]
            i += 3
        elif a == "--pixel":
            req["flags"]["pixel"] = [int(rest[i + 1]), int(rest[i + 2])]
            i += 3
        elif a in ("--camera", "--start-at", "--speed", "--timeout", "-n", "-r"):
            req["flags"][a.lstrip("-").replace("-", "_")] = rest[i + 1]
            i += 2
        elif a in ("--no-start-at", "--ready", "--arm-only", "--keep-arm"):
            req["flags"][a.lstrip("-").replace("-", "_")] = True
            i += 1
        else:
            req["pos"].append(a)
            i += 1
    if cmd in ("run",) and req["pos"]:
        req["pos"][0] = str((Path.cwd() / req["pos"][0]).resolve())
    return req


def main() -> int:
    req = parse(sys.argv[1:])
    timeout = 30.0 if req["cmd"] in QUICK else 60.0
    if req["cmd"] == "wait":
        timeout = float(req["flags"].get("timeout", 600)) + 30
    r = call(req, timeout)
    clock = r.pop("clock", None)
    if clock:
        print(clock)
    for n in r.pop("notices", []) or []:
        print("=== " + n.replace("\n", "\n    ") + "\n")
    if "error" in r:
        print("error: " + str(r["error"]))
        return 1
    text = r.get("text")
    if text is not None:
        print(text)
    else:
        print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
