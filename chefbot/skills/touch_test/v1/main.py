"""Touch test, laptop side (A): the hand pointing down over the counter, then down one 15 Hz step at a time until
Franka's force estimate (proprio ee_wrench_root) says it touched; hold 1.5 s; back up. See skill.yaml."""

import math
import time

import numpy as np

HZ = 15.0
TIPS = 0.148  # m: fingertips from the flange (tcp.py touch)
R_DOWN = np.array([[0.70739, -0.70683, 0.0], [-0.70683, -0.70739, 0.0], [0.0, 0.0, -1.0]])  # gemini_ready_v1's


def _quat_wxyz(R):
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    k = int(np.argmax([t, R[0, 0], R[1, 1], R[2, 2]]))
    if k == 0:
        w = math.sqrt(max(1.0 + t, 0.0)) / 2
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    elif k == 1:
        x = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0)) / 2
        w, y, z = (R[2, 1] - R[1, 2]) / (4 * x), (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)
    elif k == 2:
        y = math.sqrt(max(1.0 - R[0, 0] + R[1, 1] - R[2, 2], 0.0)) / 2
        w, x, z = (R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), (R[1, 2] + R[2, 1]) / (4 * y)
    else:
        z = math.sqrt(max(1.0 - R[0, 0] - R[1, 1] + R[2, 2], 0.0)) / 2
        w, x, y = (R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z)
    q = [float(w), float(x), float(y), float(z)]
    return q if q[0] >= 0 else [-v for v in q]


Q = _quat_wxyz(R_DOWN)


def _row(p, g=0.0):
    return [float(p[0]), float(p[1]), float(p[2]), *Q, g]


def _line(robot, a, b, speed):
    n = max(10, int(math.ceil(np.linalg.norm(b - a) / speed * HZ)))
    return robot.act_arm([_row(a + (b - a) * k / n) for k in range(1, n + 1)])


def _still(robot, p, max_s=6.0):
    q0, calm, t = np.array(robot.proprio()["arm_q"]), 0, 0.0
    while calm < 2 and t < max_s:
        robot.act_arm([_row(p)] * 5)
        q = np.array(robot.proprio()["arm_q"])
        calm = calm + 1 if np.abs(q - q0).max() < 0.0015 else 0
        q0, t = q, t + 5 / HZ
    return t


def run(robot, x=0.45, y=0.12, tips_z=0.545, speed_mps=0.03, thresh_n=4.0, max_travel_m=0.09, mode="laptop"):
    p = robot.proprio()
    F0 = np.array(p["flange_pose_root"])
    start = np.array([x, y, tips_z + TIPS])  # the flange over the spot (pointing down: the tips TIPS below it)
    _line(robot, F0[:3, 3], start, 0.06)
    waited = _still(robot, start)
    robot.log(f"at start: flange {np.round(start, 3).tolist()}, still after {waited:.1f} s")
    if mode != "laptop":
        return {"ok": True, "reason": "at the start pose", "start_flange": start.round(4).tolist()}
    if "ee_wrench_root" not in robot.proprio():
        return {"ok": False, "reason": "no ee_wrench_root in proprio (the onboard server doesn't stream it)"}
    dz = speed_mps / HZ
    z, base, n, hit, t0 = start[2], [], 0, None, time.time()
    log = []
    while start[2] - z < max_travel_m:
        z -= dz
        robot.act_arm([_row([start[0], start[1], z])])  # one control step
        pr = robot.proprio()
        fz = float(pr["ee_wrench_root"][2])
        n += 1
        log.append((round(time.time() - t0, 3), round(z, 4), round(fz, 2), pr.get("state_age_s")))
        if n <= 6:  # the moving baseline: the first 0.4 s of the descent (still far above the counter)
            base.append(fz)
            continue
        b = float(np.mean(base))
        if fz < b - thresh_n or abs(fz) > 25.0:
            hit = n
            break
    t_detect = time.time() - t0
    pr = robot.proprio()
    held = np.array(pr["flange_pose_root"])[:3, 3]
    robot.act_arm([_row(held)] * int(1.5 * HZ))  # hold where it is now (measured), not where it was told to go
    robot.log(f"descent: {n} steps, {'contact' if hit else 'no contact'} after {t_detect:.2f} s; commanded z {z:.4f}, "
              f"flange held at {held[2]:.4f}; baseline {np.mean(base):.2f} N; last ticks {log[-4:]}")
    _line(robot, held, start, 0.03)
    return {"ok": hit is not None, "reason": "contact" if hit else "no contact within max_travel_m", "steps": n,
            "t_detect_s": round(t_detect, 3), "commanded_z": round(z, 4), "held_flange_z": round(float(held[2]), 4),
            "baseline_fz": round(float(np.mean(base)), 2), "ticks": log}
