"""Touch test, robot side (B; 2026-11-19 arm-probe): from where the arm is (the hand pointing down over the counter,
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
    ap.add_argument("--speed", type=float, default=0.03)
    ap.add_argument("--thresh", type=float, default=4.0)
    ap.add_argument("--max-travel", type=float, default=0.09)
    ap.add_argument("--hz", type=float, default=500.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry", action="store_true", help="read and compute, write nothing")
    a = ap.parse_args()
    r = redis.Redis()
    ctl = (r.get(CTL_KEY) or b"").decode()
    q = vec(r, Q_KEY)
    dq = vec(r, DQ_KEY)
    F0, _ = fk_jac(q)
    problems = []
    if ctl != "joint_controller":
        problems.append(f"controller is {ctl!r}")
    if np.abs(dq).max() > 0.01:
        problems.append(f"arm moving ({np.abs(dq).max():.3f} rad/s)")
    if F0[2, 2] > -0.97:
        problems.append(f"hand not pointing down (flange z axis {np.round(F0[:3, 2], 2).tolist()})")
    if vec(r, F_KEY) is None:
        problems.append("no O_F_ext_hat_K (OpenSai's driver, not ChefBot's?)")
    if problems:
        sys.exit("refused: " + "; ".join(problems))
    print(f"start: flange {np.round(F0[:3, 3], 4).tolist()}, speed {a.speed} m/s, thresh {a.thresh} N, {a.hz:.0f} Hz"
          f"{' (dry)' if a.dry else ''}")
    put = (lambda qq: None) if a.dry else (lambda qq: r.set(GOAL_KEY, json.dumps([float(x) for x in qq])))
    p0, R0 = F0[:3, 3].copy(), F0[:3, :3].copy()
    q_cmd = q.copy()
    dt = 1.0 / a.hz
    base, hit, t_hit, n, fz = [], None, None, 0, 0.0
    t0 = time.monotonic()
    nxt = t0
    ticks = []
    try:
        while True:
            t = time.monotonic() - t0
            depth = a.speed * t
            if depth > a.max_travel:
                break
            pipe = r.pipeline(transaction=False)
            pipe.get(F_KEY)
            pipe.get(Q_KEY)
            fraw, qraw = pipe.execute()
            f = np.array(json.loads(fraw))
            fz = float(f[2])
            n += 1
            if t < 0.4:
                base.append(fz)
            elif fz < np.mean(base) - a.thresh or np.abs(f[:3]).max() > 25.0:
                hit, t_hit = n, t
                break
            # the goal: the flange depth below the start, same orientation (damped least squares on the commanded joints)
            Fc, J = fk_jac(q_cmd)
            e_p = (p0 - np.array([0, 0, depth])) - Fc[:3, 3]
            Rc = Fc[:3, :3]
            e_r = 0.5 * sum(np.cross(Rc[:, i], R0[:, i]) for i in range(3))
            v = np.r_[np.array([0, 0, -a.speed]) + 20.0 * e_p, 5.0 * e_r]
            JJ = J @ J.T + 1e-4 * np.eye(6)
            q_cmd = np.clip(q_cmd + J.T @ np.linalg.solve(JJ, v) * dt, LIMITS[:, 0], LIMITS[:, 1])
            put(q_cmd)
            if n % 25 == 0:
                ticks.append((round(t, 3), round(float(Fc[2, 3]), 4), round(fz, 2)))
            nxt += dt
            s = nxt - time.monotonic()
            if s > 0:
                time.sleep(s)
            else:
                nxt = time.monotonic()
    except KeyboardInterrupt:
        pass
    # freeze where the arm is now (measured), hold
    q_now = vec(r, Q_KEY)
    put(q_now)
    t_freeze = time.monotonic() - t0
    Fn, _ = fk_jac(q_now)
    time.sleep(1.5)
    res = {"speed": a.speed, "hz": a.hz, "thresh": a.thresh, "contact": hit is not None, "t_detect_s": t_hit,
           "t_freeze_s": round(t_freeze, 4), "ticks": n, "rate_hz": round(n / max(t_freeze, 1e-9), 1),
           "baseline_fz": round(float(np.mean(base)) if base else float("nan"), 2), "fz_at_detect": round(fz, 2),
           "commanded_flange_z_at_detect": round(float(fk_jac(q_cmd)[0][2, 3]), 4),
           "measured_flange_z_at_freeze": round(float(Fn[2, 3]), 4), "start_flange_z": round(float(p0[2]), 4),
           "progress": ticks}
    print(json.dumps({k: v for k, v in res.items() if k != "progress"}))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    # back up to the start: the goal walked back in 2 s (OpenSai's OTG smooths it)
    q_from = vec(r, Q_KEY)
    for k in range(1, 201):
        put(q_from + (q - q_from) * k / 200)
        time.sleep(0.01)
    print("back at the start")


if __name__ == "__main__":
    main()
