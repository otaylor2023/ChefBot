"""Measure the Franka Hand's command behaviour on the robot, for embodiments/grippers/franka_hand_behavior.yaml (whose
stall_s and move_hold_n are estimates until this runs) and to check that ChefBot's gripper driver reports each
command's result as that file defines it (the sims' hand gives the same).

On the robot computer, with launch.sh up (ChefBot's gripper driver: chefbot/onboard/drivers/gripper) and no run using
the gripper; the arm can be held or floating. It talks to the driver's Redis keys directly, as robot_io does.

    cd ~/ChefBot && ~/chefbot_calib/env/bin/python -m chefbot.onboard.calibration.gripper_behavior [--out FILE]

It asks for an object between the fingers twice (something ~2 cm wide, then something thin, ~1-3 mm: a folded card)
and for a tug once. Writes a JSON report (default ~/gripper_behavior_<time>.json) and prints a summary: per command,
the result the driver reported, the final width, how long the fingers moved, and how long after they stopped the
command ended (that's stall_s).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import redis

from chefbot.onboard import keys as K

POLL_S = 0.005


def _f(r, key) -> float | None:
    v = r.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _s(r, key) -> str | None:
    v = r.get(key)
    return None if v is None else (v.decode() if isinstance(v, bytes) else str(v))


def command(r, mode: str, width: float, speed: float, force: float, timeout_s: float = 15.0) -> dict:
    """Send one command as robot_io does and follow it to its end: the width trace, when the fingers stopped, when the
    driver said it ended, its result."""
    new = {K.GRIPPER_DESIRED_WIDTH: str(width), K.GRIPPER_DESIRED_SPEED: str(speed), K.GRIPPER_DESIRED_FORCE: str(force),
           K.GRIPPER_MODE: mode}  # fmt: skip
    old = {k: _s(r, k) for k in new}
    changed = any(old[k] is None or abs(float(old[k]) - float(v)) > 1e-9 for k, v in new.items() if k != K.GRIPPER_MODE) or old[K.GRIPPER_MODE] != mode
    if changed:
        r.set(K.GRIPPER_RESULT, "")
        r.set(K.GRIPPER_BUSY, "1")
    t0 = time.monotonic()
    for k, v in new.items():
        r.set(k, v)
    trace, last_w, moving_until = [], None, t0
    while time.monotonic() - t0 < timeout_s:
        t = time.monotonic() - t0
        w = _f(r, K.GRIPPER_CURRENT_WIDTH)
        busy = _s(r, K.GRIPPER_BUSY)
        trace.append([round(t, 4), w, busy])
        if w is not None and last_w is not None and abs(w - last_w) > 2e-5:
            moving_until = time.monotonic()
        last_w = w
        if busy == "0" and t > 0.05:
            break
        time.sleep(POLL_S)
    t_end = time.monotonic() - t0
    return {"mode": mode, "width": width, "speed": speed, "force": force, "changed": changed,
            "result": _s(r, K.GRIPPER_RESULT), "busy_at_end": _s(r, K.GRIPPER_BUSY), "error": _s(r, K.GRIPPER_ERROR),
            "final_width_m": _f(r, K.GRIPPER_CURRENT_WIDTH), "end_s": round(t_end, 3),
            "moved_s": round(moving_until - t0, 3), "ended_after_stop_s": round(t_end - (moving_until - t0), 3),
            "trace": trace}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser(f"~/gripper_behavior_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    ap.add_argument("--speed", type=float, default=0.05)
    a = ap.parse_args()
    r = redis.Redis(host="127.0.0.1", port=6379)
    if _s(r, K.GRIPPER_READY) != "1":
        print("the gripper driver isn't ready (launch.sh up? still homing?)")
        return 1
    if _s(r, K.GRIPPER_BUSY) is None:
        print("no gripper::busy key: is ChefBot's gripper driver running (not OpenSai's)? launch.sh says which")
        return 1
    max_w = _f(r, K.GRIPPER_MAX_WIDTH) or 0.078
    v = a.speed
    steps: list[tuple[str, dict]] = []

    def run(name, *args, expect=None, **kw):
        res = command(r, *args, **kw)
        res["name"], res["expect"] = name, expect
        ok = expect is None or res["result"] in (expect if isinstance(expect, tuple) else (expect,))
        print(f"  {name:28s} result {str(res['result']):14s} width {res['final_width_m'] or 0:.4f} m  moved {res['moved_s']:.2f} s, "
              f"ended {res['ended_after_stop_s']:.3f} s after stopping  {'ok' if ok else 'EXPECTED ' + str(expect)}")  # fmt: skip
        steps.append((name, res))
        return res

    print("empty hand:")
    run("open (max width)", "m", max_w, v, 20.0, expect="reached")
    run("grasp, empty", "g", 0.0, v, 10.0, expect="empty")
    run("move to 40 mm", "m", 0.04, v, 20.0, expect="reached")
    run("same command again", "m", 0.04, v, 20.0, expect="reached")  # unchanged keys: no command to the driver
    input("\nPut something ~2 cm wide between the fingers (hold it there), then Enter: ")
    run("grasp 10 N on ~2 cm", "g", 0.0, v, 10.0, expect="held")
    run("open", "m", max_w, v, 20.0, expect="reached")
    input("Hold the same object between the fingers again, then Enter: ")
    run("move to 0 mm on ~2 cm", "m", 0.0, v, 20.0, expect="stopped_short")
    hold = input("Tug the object gently: does the move (not a grasp) hold it? [firm / loose / slips]: ").strip()
    run("open", "m", max_w, v, 20.0, expect="reached")
    input("Put something thin (~1-3 mm: a folded card) between the fingers, then Enter: ")
    thin = run("grasp 10 N on ~2 mm", "g", 0.0, v, 10.0, expect=("empty", "held"))
    run("open", "m", max_w, v, 20.0, expect="reached")

    stops = [res["ended_after_stop_s"] for _n, res in steps if res["changed"] and res["moved_s"] > 0.05]
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "max_width_m": max_w, "speed_mps": v,
              "move_hold_by_hand": hold, "thin_grasp_width_m": thin["final_width_m"],
              "stall_s_measured": sorted(stops), "steps": [res for _n, res in steps]}  # fmt: skip
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    if stops:
        med = sorted(stops)[len(stops) // 2]
        print(f"\nthe driver reported the end {med:.3f} s (median) after the fingers stopped: franka_hand_behavior.yaml stall_s")
    print(f"a move stopped short held the object: {hold!r} (move_hold_n is a guess: 3 N)")
    print(f"report: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
