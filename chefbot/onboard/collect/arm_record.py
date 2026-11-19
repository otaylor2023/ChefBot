"""Robot-side arm recorder: READ-ONLY. Samples the Franka arm and gripper from Redis as fast as it can (~500 Hz
target) and writes them to a JSON-lines file, with the force at the fingertips worked out from the joint torques.
It never writes to Redis and commands nothing: run it beside launch.sh / run_real to see what the arm does.

Self-contained (numpy + redis, the onboard server's env ~/chefbot_calib/env); imports nothing from chefbot.

    python arm_record.py OUT.jsonl [--hz 500] [--seconds 0] [--tips 0.148] [--quiet]
    Ctrl-C / SIGTERM stops it cleanly; a summary goes to OUT.summary.json.

Each line:  t (wall, s), q, dq (rad, rad/s), tau (measured joint torque), g (libfranka's gravity torque),
            goal (the joint controller's goal), ctl (active controller), w (gripper width, m),
            gm / gw / gf / gs (gripper mode, desired width, desired force, grasp_success),
            f (fingertips' force from the environment on the hand, N, arm base frame: x fwd, y left, z up;
               holding a weight gives f_z ~ -m g), m (moment there, N m)
Only lines where something changed are written (the arm still and nothing new: one line every 0.1 s).

The force is tau - g pushed through the fingertips' Jacobian (least squares, as onboard/calibration/tcp.py does).
While the arm accelerates it also contains inertia and friction: trust it when the arm is still or slow.
The torque sensors have offsets (joint 2 ~1.4 N m): look at changes, not absolute values.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import redis

A = "opensai::controllers::FrankaRobot"
S = "opensai::sensors::FrankaRobot"
G = "opensai::FrankaRobot::gripper"
KEYS = {
    "q": f"{S}::joint_positions",
    "dq": f"{S}::joint_velocities",
    "tau": f"{S}::joint_torques",
    "g": f"{S}::model::robot_gravity",
    "goal": f"{A}::joint_controller::joint_task::goal_position",
    "ctl": f"{A}::active_controller_name",
    "w": f"{G}::current_width",
    "gm": f"{G}::mode",
    "gw": f"{G}::desired_width",
    "gf": f"{G}::desired_force",
    "gs": f"{G}::grasp_success",
    # Franka's own estimates (ChefBot's arm driver build, onboard/drivers/franka, on the robot 2026-11-18; absent
    # with OpenSai's driver): the wrench on the end effector in the arm base frame, and each joint's external torque
    "fx": f"{S}::O_F_ext_hat_K",
    "tx": f"{S}::tau_ext_hat_filtered",
    "gb": f"{G}::busy",
    "gr": f"{G}::result",
}
VECTORS = ("q", "dq", "tau", "g", "goal", "fx", "tx")
NUMBERS = ("w", "gw", "gf")

# Franka's modified-DH parameters (chefbot/interface/fr3.py, copied: this file runs without chefbot)
DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]  # fmt: skip
FLANGE_D = 0.107


def _link(a, d, alpha, th):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def tip_jacobian(q, tips_m):
    """6x7 geometric Jacobian of the fingertips' point (tips_m along the flange's z), arm base frame; and the flange."""
    T, fs = np.eye(4), []
    for (a, d, al), th in zip(DH, q):
        T = T @ _link(a, d, al, th)
        fs.append(T)
    F = T @ _link(0.0, FLANGE_D, 0.0, 0.0)
    o = F[:3, 3] + F[:3, 2] * tips_m
    J = np.zeros((6, 7))
    for i in range(7):
        z, p = fs[i][:3, 2], fs[i][:3, 3]
        J[:3, i] = np.cross(z, o - p)
        J[3:, i] = z
    return J, F


def wrench(q, tau_ext, tips_m):
    J, _ = tip_jacobian(q, tips_m)
    w, *_ = np.linalg.lstsq(J.T, tau_ext, rcond=None)
    return w[:3], w[3:]


def _vec(b):
    if b is None:
        return None
    try:
        v = json.loads(b)
        return [float(x) for x in v] if isinstance(v, list) else None
    except (ValueError, TypeError):
        return None


def _num(b):
    try:
        return float(b)
    except (TypeError, ValueError):
        return None


def _txt(b):
    return None if b is None else (b.decode() if isinstance(b, bytes) else str(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hz", type=float, default=500.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: until Ctrl-C)")
    ap.add_argument("--tips", type=float, default=0.148, help="fingertips from the flange (m; tcp.py touch, 2026-11-06)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6379)
    ap.add_argument("--quiet", action="store_true", help="no live status line")
    a = ap.parse_args()

    r = redis.Redis(host=a.host, port=a.port)
    r.ping()
    names = list(KEYS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # what the drivers have on Redis now (key names only: for knowing what else could be read)
    meta = {"started": time.time(), "hz": a.hz, "tips_m": a.tips, "keys": KEYS,
            "redis_keys": sorted(_txt(k) for k in r.scan_iter("opensai::*", count=500))}
    Path(str(a.out) + ".meta.json").write_text(json.dumps(meta, indent=1))

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("now", True))
    period = 1.0 / a.hz
    t0 = time.time()
    n_read = n_written = 0
    last_line_t = 0.0
    prev = None
    gaps = []  # (t, s) where a read took far longer than the period
    last_status = 0.0
    fmax = 0.0
    with open(a.out, "w") as out:
        try:
            nxt = time.monotonic()
            while not stop["now"]:
                if a.seconds and time.time() - t0 > a.seconds:
                    break
                tr = time.time()
                p = r.pipeline(transaction=False)
                for k in names:
                    p.get(KEYS[k])
                raw = dict(zip(names, p.execute()))
                n_read += 1
                s = {k: _vec(raw[k]) for k in VECTORS}
                s.update({k: _num(raw[k]) for k in NUMBERS})
                s.update({k: _txt(raw[k]) for k in ("ctl", "gm", "gs", "gb", "gr")})
                if s["q"] and s["tau"] and s["g"] and len(s["q"]) == 7:
                    f, m = wrench(np.array(s["q"]), np.array(s["tau"]) - np.array(s["g"]), a.tips)
                    s["f"] = [round(float(x), 3) for x in f]
                    s["m"] = [round(float(x), 3) for x in m]
                key = {k: v for k, v in s.items() if k not in ("f", "m")}
                if key != prev or tr - last_line_t >= 0.1:
                    out.write(json.dumps({"t": round(tr, 4), **s}, separators=(",", ":")) + "\n")
                    n_written += 1
                    last_line_t = tr
                    prev = key
                if "f" in s:
                    fmax = max(fmax, float(np.linalg.norm(s["f"])))
                if not a.quiet and tr - last_status > 0.5:
                    last_status = tr
                    dq = max(abs(x) for x in s["dq"]) if s["dq"] else float("nan")
                    f = (s["fx"][:3] if s.get("fx") else None) or s.get("f") or [float("nan")] * 3
                    w = s["w"] if s["w"] is not None else float("nan")
                    sys.stderr.write(f"\r{tr - t0:7.1f} s  {s['ctl'] or '-':16s} |dq|max {dq:5.2f} rad/s  "
                                     f"width {w * 1000:5.1f} mm  F{'(franka)' if s.get('fx') else '(ours)'} x {f[0]:6.1f} y {f[1]:6.1f} z {f[2]:6.1f} N   ")
                    sys.stderr.flush()
                nxt += period
                dt = nxt - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
                else:
                    if -dt > 10 * period:
                        gaps.append((round(tr - t0, 3), round(-dt, 4)))
                    nxt = time.monotonic()
        except KeyboardInterrupt:
            pass
    dur = time.time() - t0
    summ = {"seconds": round(dur, 2), "reads": n_read, "read_hz": round(n_read / max(dur, 1e-9), 1),
            "lines": n_written, "max_tip_force_n": round(fmax, 2), "late_reads": gaps[:50], "n_late": len(gaps)}
    Path(str(a.out) + ".summary.json").write_text(json.dumps(summ, indent=1))
    sys.stderr.write(f"\n{json.dumps(summ)}\n")


if __name__ == "__main__":
    main()
