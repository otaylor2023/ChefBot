"""The robot-side run log (a starter tool: change it, replace it, add to it): what the robot sensed and did, as the
robot knows it, nothing a simulator alone knows. One JSON line per record in robot_log.jsonl:

    {"k": "step", "t", "by": who held the robot, "held": true if it held its last command, "mode", "target": the row
     sent, "base": [x, y, yaw] in odom, "flange": [x, y, z] in odom, "q": the arm's joints, "grip_m": the fingers'
     width, "grip_cmd": the hand's last command, "err": the step's tracking errors, "link"}       every EVERY-th step
    {"k": "request", "t", "ref", "op", "n_rows"?, "cameras"?, "args"?, "error"?}                 what each program asked
    {"k": "event", "t", "type", ...}                                                             halted, offline, back,
                                                                                                 monitors' events, ...

Read it with `python -m <runtime> log OUT/robot_log.jsonl` (a summary) or any JSON-lines tool.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

EVERY = 3  # steps between step records (15 Hz / 3: 5 a second)


def _r(v, n: int = 4):
    if isinstance(v, float):
        return round(v, n)
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    if isinstance(v, dict):
        return {k: _r(x, n) for k, x in v.items()}
    return v


class RunLog:
    def __init__(self, path: Path, every: int = EVERY):
        self.f = open(path, "w")
        self.every, self.n, self.lock = every, 0, threading.Lock()
        self._held = None

    def _write(self, rec: dict) -> None:
        with self.lock:
            if not self.f.closed:
                self.f.write(json.dumps(rec, default=str) + "\n")

    def step(self, world, row, mode, rec, held, by) -> None:
        self.n += 1
        if self.n % self.every and held == self._held:
            return
        self._held = held
        out = {"k": "step", "t": round(world.time_s, 3), "by": by, "held": held, "mode": mode, "target": _r(list(row)), "link": world.link}
        try:
            p = world.proprio()
            out.update(base=_r(p["base_pose_odom"]), flange=_r([r[3] for r in p["flange_pose_odom"][:3]]), q=_r(p["arm_q"], 3),
                       grip_m=_r(p["gripper_width_m"]), grip_cmd=p.get("gripper_command"))  # fmt: skip
        except Exception as e:  # noqa: BLE001  (offline)
            out["sense_error"] = str(e)[:200]
        if rec:
            out["err"] = _r({k: rec[k] for k in ("pos_error_m", "rot_error_rad", "base_error_m") if k in rec})
        self._write(out)

    def request(self, t: float, ref: str, req: dict, resp: dict) -> None:
        op = req.get("op")
        out = {"k": "request", "t": round(t, 3), "ref": ref, "op": op}
        if "rows" in req:
            out["n_rows"] = len(req["rows"] or [])
        if op == "observe":
            out["cameras"] = req.get("cameras")
        if op in ("call_start", "monitor_start"):
            out["name"], out["args"] = req.get("name"), req.get("args")
        if op in ("gripper_move", "gripper_grasp", "action_start", "action_replace", "action_cancel"):
            out["args"] = {k: v for k, v in req.items() if k != "op"}
        if resp.get("error"):
            out["error"] = str(resp["error"])[:300]
        self._write(out)

    def event(self, t: float, ev: dict) -> None:
        self._write({"k": "event", "t": round(t, 3), **ev})

    def close(self) -> None:
        with self.lock:
            self.f.close()


def summary(path: Path) -> str:
    """A few lines: how long, who held the robot, the events, the errors."""
    steps, events, errors, holders = [], [], [], {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["k"] == "step":
            steps.append(r)
            holders[r.get("by")] = holders.get(r.get("by"), 0) + 1
        elif r["k"] == "event":
            events.append(r)
        elif r.get("error"):
            errors.append(r)
    out = [f"{len(steps)} step records, {steps[-1]['t'] if steps else 0} s; held by {holders}"]
    out += [f"  event t={e['t']}: {e.get('type')} {e.get('reason') or e.get('from') or ''}" for e in events if e.get("type") != "tick"][:40]
    out += [f"  error t={e['t']}: {e['ref']} {e['op']}: {e['error']}" for e in errors][:40]
    return "\n".join(out)
