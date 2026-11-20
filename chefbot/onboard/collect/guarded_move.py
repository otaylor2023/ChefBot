"""(guarded_move.py, from touch_robot.py) Guarded straight move on the robot computer: the hand along --dir at --speed
until the force along that direction (Franka's O_F_ext_hat_K: the hand pushing on something reads as F . dir rising)
rises --thresh over its rolling baseline, then the goal freezes at the measured joints; optionally back off and/or
return to the start. Prints and saves where it touched. MOVES THE ARM: as touch_robot.py's rules (no laptop client,
joint_controller, the arm still). Ctrl-C freezes it.

    python guarded_move.py --dir 0 1 0 --speed 0.015 --thresh 0.8 --max-travel 0.03 [--backoff 0.003] [--ret] [--out f]
    --no-detect: just the move (--max-travel along --dir), no contact stop (the abort at 25 N stays)

Below, touch_robot.py's original note:
Touch test, robot side (B; 2026-11-19 arm-probe): from where the arm is (the hand pointing down over the counter,
put there by skills/touch_test/v1 mode=position), straight down at --speed in a --hz loop on the robot computer itself,
reading Franka's force estimate (O_F_ext_hat_K) from Redis and writing the joint controller's goal to Redis, until
f_z drops --thresh below its moving baseline; then the goal is frozen at the measured joints for 1.5 s, and the arm
goes back up to where it started.

MOVES THE ARM. Run only with no laptop client on the onboard server (it would write goals too), OpenSai on its
joint_controller, the arm still, the hand pointing down, a clear counter below. Ctrl-C freezes the goal where the arm is.

    python touch_robot.py --speed 0.03 [--thresh 4] [--max-travel 0.09] [--hz 500] [--out trial.json]

Self-contained (numpy + redis): the FR3's kinematics copied from chefbot/interface/fr3.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import redis

S = "opensai::sensors::FrankaRobot"
A = "opensai::controllers::FrankaRobot"
Q_KEY, DQ_KEY, F_KEY = f"{S}::joint_positions", f"{S}::joint_velocities", f"{S}::O_F_ext_hat_K"
GOAL_KEY, CTL_KEY = f"{A}::joint_controller::joint_task::goal_position", f"{A}::active_controller_name"
DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]  # fmt: skip
FLANGE_D = 0.107
LIMITS = np.array([[-2.7437, 2.7437], [-1.7837, 1.7837], [-2.9007, 2.9007], [-3.0421, -0.1518], [-2.8065, 2.8065],
                   [0.5445, 4.5169], [-3.0159, 3.0159]])  # fmt: skip


def _link(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def fk_jac(q):
    T, fs = np.eye(4), []
    for (a, d, al), th in zip(DH, q):
        T = T @ _link(a, d, al, th)
        fs.append(T)
    F = T @ _link(0.0, FLANGE_D, 0.0, 0.0)
    J = np.zeros((6, 7))
    for i in range(7):
        z, p = fs[i][:3, 2], fs[i][:3, 3]
        J[:3, i] = np.cross(z, F[:3, 3] - p)
        J[3:, i] = z
    return F, J


def vec(r, k):
    v = r.get(k)
    return None if v is None else np.array(json.loads(v), dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=float, nargs=3, required=True, help="direction, arm base frame (normalized)")
    ap.add_argument("--speed", type=float, default=0.015)
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--max-travel", type=float, default=0.03)
    ap.add_argument("--backoff", type=float, default=0.0, help="after contact, back off this far (m)")
    ap.add_argument("--ret", action="store_true", help="afterwards, back to the start")
    ap.add_argument("--no-detect", action="store_true")
    ap.add_argument("--hz", type=float, default=500.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = np.array(a.dir, dtype=float)
    d /= np.linalg.norm(d)
    r = redis.Redis()
    ctl = (r.get(CTL_KEY) or b"").decode()
    q, dq = vec(r, Q_KEY), vec(r, DQ_KEY)
    F0, _ = fk_jac(q)
    problems = []
    if ctl != "joint_controller":
        problems.append(f"controller is {ctl!r}")
    if np.abs(dq).max() > 0.01:
        problems.append(f"arm moving ({np.abs(dq).max():.3f} rad/s)")
    if vec(r, F_KEY) is None:
        problems.append("no O_F_ext_hat_K")
    if a.max_travel > 0.10:
        problems.append("max travel over 10 cm")
    if problems:
        sys.exit("refused: " + "; ".join(problems))
    put = lambda qq: r.set(GOAL_KEY, json.dumps([float(x) for x in qq]))  # noqa: E731

    def line(p_from, R0, q_start, direction, dist, speed, detect, thresh):
        """Goal along the line; returns (hit, t, depth, f_along, baseline, q_cmd)."""
        q_cmd, dt = q_start.copy(), 1.0 / a.hz
        hist, t0 = [], time.monotonic()
        nxt = t0
        hit, f_al, base = False, 0.0, float("nan")
        while True:
            t = time.monotonic() - t0
            depth = min(speed * t, dist)
            pipe = r.pipeline(transaction=False)
            pipe.get(F_KEY)
            f = np.array(json.loads(pipe.execute()[0]))
            f_al = float(f[:3] @ direction)
            hist.append((t, f_al))
            if np.abs(f[:3]).max() > 25.0:
                hit = True
                break
            old = [x for (tt, x) in hist if t - 0.35 <= tt <= t - 0.1]
            if detect and t > 0.35 and old:
                base = float(np.median(old))
                if f_al - base > thresh:
                    hit = True
                    break
            if depth >= dist and (not detect or t > dist / speed + 0.3):
                break
            Fc, J = fk_jac(q_cmd)
            e_p = (p_from + direction * depth) - Fc[:3, 3]
            Rc = Fc[:3, :3]
            e_r = 0.5 * sum(np.cross(Rc[:, i], R0[:, i]) for i in range(3))
            v = np.r_[direction * (speed if depth < dist else 0.0) + 20.0 * e_p, 5.0 * e_r]
            q_cmd = np.clip(q_cmd + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), v) * dt, LIMITS[:, 0], LIMITS[:, 1])
            put(q_cmd)
            nxt += dt
            s = nxt - time.monotonic()
            time.sleep(s) if s > 0 else None
            if s <= 0:
                nxt = time.monotonic()
        return hit, t, depth, f_al, base

    p0, R0 = F0[:3, 3].copy(), F0[:3, :3].copy()
    res = {"dir": d.tolist(), "speed": a.speed, "thresh": a.thresh, "start_flange": p0.round(5).tolist()}
    try:
        hit, t, depth, f_al, base = line(p0, R0, q, d, a.max_travel, a.speed, not a.no_detect, a.thresh)
    except KeyboardInterrupt:
        hit, t, depth, f_al, base = False, float("nan"), float("nan"), float("nan"), float("nan")
    q_now = vec(r, Q_KEY)
    put(q_now)
    Fn, _ = fk_jac(q_now)
    res.update({"contact": bool(hit) and not a.no_detect, "t_s": round(t, 4), "commanded_travel_m": round(depth, 5),
                "f_along_n": round(f_al, 2), "baseline_n": round(base, 2),
                "flange_at_stop": Fn[:3, 3].round(5).tolist(),
                "travel_at_stop_m": round(float((Fn[:3, 3] - p0) @ d), 5)})
    time.sleep(0.5)
    if hit and a.backoff > 0:
        qb = vec(r, Q_KEY)
        Fb, _ = fk_jac(qb)
        line(Fb[:3, 3], R0, qb, -d, a.backoff, 0.01, False, 0)
        time.sleep(0.3)
    if a.ret:
        q_from = vec(r, Q_KEY)
        for k in range(1, 151):
            put(q_from + (q - q_from) * k / 150)
            time.sleep(0.01)
        time.sleep(0.5)
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
