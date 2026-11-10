"""The robot as an agent, a monitor or anything run inside an agent sees it (interface agent-v1): chefbot-v1's robot
(skill_api.py beside this file; everything there works the same: proprio, observe, act, act_arm, act_joints,
act_base, gripper_move, gripper_grasp, llm, detect, segment, astra, budget, log, save_image) plus what lets programs
work together:

    robot.call(name, **args)              run another program and wait for what it returns (it takes the robot):
                                          {"ok", "end" ("returned", "raised", "exited", "stopped"), "returned",
                                           "error", "world_s"}
    ticket = robot.call_start(name, ...)  ... or start it and go on: robot.call_poll(ticket), call_wait, call_cancel
    mid = robot.monitor(name, **args)     start a monitor: it watches (observe and proprio; it never moves) and emits
    robot.monitor_stop(mid)
    robot.events(wait_s=0)                the events sent to you since you last asked: from your monitors, from what
                                          you called, each one's end ({"type": "done", "ticket", ...} /
                                          {"type": "monitor_ended", ...}), and the runtime's about the robot
                                          ({"type": "robot_halted" | "robot_offline" | "robot_online", "reason"})
    robot.emit("door_moving", deg=12)     (a monitor, or anything you called) send an event to whoever started you
    robot.ask(question)                   ask whoever started you and wait for the answer (it answers with robot.answer)
    robot.link()                          {"link": "online" | "halted" | "offline", "reason"}
    robot.observe(cameras, size=(w, h))   as chefbot-v1's, optionally small (a cheap look, K to match)

Names are those your manifest's `calls` gives the programs (agent.yaml: `calls: {open: skills/open_fridge/v163}`:
robot.call("open")). Whoever holds the robot is the only one that may move it: while a program you called holds it,
you may observe, think, run monitors and read events, but your commands are refused. The world never waits: it goes
on in real time while anyone thinks or waits. Your time and model budget are shared with what you call.

The robot. The safety floor under every program is the robot's own (its speed caps, joint limits, the body's
keep-out, SafetyStop and the hold on a fault): a refused command halts the robot for the rest of the run ("robot
halted: ..."; robot_halted). If the robot drops off (its link, its drivers), it holds by itself, your commands fail
("robot offline: ..."), you get robot_offline, and robot_online when it is back (control resumes where it is).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skill_api import EpisodeOver, Robot as _Robot, _guard, _with_root  # noqa: E402,F401


class Robot(_Robot):
    # -- calling ---------------------------------------------------------------------

    def call(self, name: str, **args) -> dict:
        """Run `name` with `args` and wait for it."""
        return self.call_wait(self.call_start(name, **args))

    def call_start(self, name: str, **args) -> int:
        return int(self._call("call_start", name=str(name), args=args)["ticket"])

    def call_poll(self, ticket: int) -> dict | None:
        """What it returned if it has ended, else None (it is still running)."""
        r = self._call("call_poll", ticket=int(ticket))
        return r["result"] if r.get("ended") else None

    def call_wait(self, ticket: int, timeout_s: float | None = None) -> dict | None:
        """Wait for it to end (at most timeout_s; None if it hasn't by then)."""
        t_end = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            left = 1.0 if t_end is None else min(1.0, max(0.0, t_end - time.monotonic()))
            r = self._call("call_poll", ticket=int(ticket), wait_s=left)
            if r.get("ended"):
                return r["result"]
            if t_end is not None and time.monotonic() >= t_end:
                return None

    def call_cancel(self, ticket: int) -> dict:
        """Stop it (the robot holds where it is now, and is yours again)."""
        return self._call("call_cancel", ticket=int(ticket))["result"]

    # -- monitors and events --------------------------------------------------------------

    def monitor(self, name: str, **args) -> int:
        return int(self._call("monitor_start", name=str(name), args=args)["monitor"])

    def monitor_stop(self, monitor: int) -> None:
        self._call("monitor_stop", monitor=int(monitor))

    def events(self, wait_s: float = 0.0) -> list[dict]:
        """The events sent to you since you last asked (waits up to wait_s for one if there are none). Each has "t"
        (world seconds), "from" (who sent it) and "type"."""
        return self._call("events", wait_s=float(wait_s))["events"]

    def emit(self, type: str, **data) -> None:
        self._call("emit", event={"type": str(type), **data})

    def ask(self, question: str, timeout_s: float = 60.0) -> str | None:
        """Ask whoever started you; their answer, or None if none came within timeout_s."""
        return self._call("ask", question=str(question), timeout_s=float(timeout_s)).get("answer")

    def answer(self, question_id: int, text: str) -> None:
        """Answer a question one of your programs asked (an event {"type": "question", "id", "question"})."""
        self._call("answer", id=int(question_id), text=str(text))

    def link(self) -> dict:
        """The robot: {"link": "online" | "halted" | "offline", "reason"}."""
        return self._call("link")

    # -- looking ---------------------------------------------------------------------------

    def observe(self, cameras: tuple[str, ...] | None = None, size: tuple[int, int] | None = None) -> dict:
        """chefbot-v1's observe; with size (width, height), the images that small (cheap), K to match."""
        r = self._call("observe", cameras=list(cameras) if cameras else None, size=list(size) if size else None)
        cams = {}
        for name, c in r["cameras"].items():
            cams[name] = {"rgb": self._get(c["rgb"]), "depth": self._get(c["depth"]) if c.get("depth") else None, "K": np.array(c["K"]),
                          "model": c.get("model", "pinhole"), "D": None if c.get("D") is None else np.array(c["D"]),
                          "cam_to_odom": np.array(c["cam_to_odom"]),
                          **({"cam_to_root": np.array(c["cam_to_root"])} if c.get("cam_to_root") is not None else {})}  # fmt: skip
        return {"proprio": _with_root(r["proprio"]), "cameras": cams}


def _main() -> None:
    """Entry point: python -I agent_api.py <program_dir> <xchg_dir>. The program's prints go to its log (stderr)."""
    program_dir, xchg = Path(sys.argv[1]), Path(sys.argv[2])
    req_out, resp_in = sys.stdout, sys.stdin
    sys.stdout = sys.stderr
    sys.path.insert(0, str(program_dir))
    os.chdir(xchg)
    sep = os.pathsep
    _guard([str(program_dir), str(xchg), sys.prefix, sys.base_prefix, os.path.dirname(os.path.abspath(__file__))]
           + os.environ.get("SKILL_ALLOW", "").split(sep), os.environ.get("SKILL_DENY", "").split(sep))  # fmt: skip
    robot = Robot(xchg, req_out, resp_in)
    t0 = time.time()
    args = json.loads((xchg / "args.json").read_text()) if (xchg / "args.json").exists() else {}
    module, fn = os.environ.get("PROGRAM_ENTRY", "main.py:run").split(":")
    returned, error = None, None
    try:
        import importlib  # noqa: PLC0415

        program = importlib.import_module(module.removesuffix(".py"))
        returned = getattr(program, fn)(robot, **args)
    except EpisodeOver as e:
        print(f"[agent_api] episode over: {e}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001  (the program's own failure: its traceback goes to its log)
        traceback.print_exc()
        error = f"{type(e).__name__}: {e}"[:300]
    finally:
        try:
            json.dumps(returned)
        except (TypeError, ValueError):
            returned = {"unserializable": repr(returned)[:500]}
        try:
            robot._call("done", wall_s=time.time() - t0, returned=returned, error=error)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    _main()
