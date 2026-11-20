"""Eyes-closed grasp on the robot computer (2026-11-19, arm-probe). From where the arm is (the hand pointing down,
open, somewhere above the object, put there by skills/feel_test/v1), with no camera: down until touch; from the
touch's height and the twist it makes, decide where the object is, correct (shift, or turn the wrist 90 deg), and
when the fingers reach the counter around it, grasp, micro-lift and feel the weight; then put it back and rise.

MOVES THE ARM AND THE GRIPPER. As guarded_move.py: no laptop client on the onboard server, joint_controller, still.

    python feel_grasp.py --counter 0.471 [--tips 0.148] [--speed 0.04] [--thresh 3] [--tries 3] [--out f.json]

The force is Franka's estimate (O_F_ext_hat_K: the wrench at the stiffness frame, which sits on the flange's axis,
in the base frame). With the hand pressing down on one point, the twist about x is (that point's y offset) x Fz and
about y is -(its x offset) x Fz: so the contact point's horizontal offset from the hand's axis is
(-dm_y / dF_z, dm_x / dF_z), changes from the moving baseline just before the touch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import redis

from guarded_move import CTL_KEY, DQ_KEY, F_KEY, GOAL_KEY, LIMITS, Q_KEY, fk_jac, vec

G = "opensai::FrankaRobot::gripper"
FINGER_M = 0.036  # a fingertip's middle from the hand's axis, open (78 mm between the pads, less ~3 mm of pad)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Arm:
    def __init__(self, r, hz=500.0):
        self.r, self.dt = r, 1.0 / hz
        self.q_cmd = vec(r, Q_KEY)
        self.log, self.t0 = [], time.monotonic()

    def now(self):
        return time.monotonic() - self.t0

    def note(self, what, **kw):
        e = {"t": round(self.now(), 3), "what": what, **kw}
        self.log.append(e)
        print(json.dumps(e), flush=True)

    def wrench(self):
        return np.array(json.loads(self.r.get(F_KEY)))

    def flange(self):
        return fk_jac(vec(self.r, Q_KEY))[0]

    BOX = None  # (xmin, xmax, ymin, ymax, zmin) for the flange, base frame: set in main; goals outside refused

    def put(self, q):
        if self.BOX is not None:
            p = fk_jac(q)[0][:3, 3]
            x0, x1, y0, y1, z0 = self.BOX
            if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] >= z0):
                self.freeze_raw()
                raise SystemExit(f"STOP: goal outside the test box: flange {np.round(p, 3).tolist()} (box {self.BOX})")
        self.r.set(GOAL_KEY, json.dumps([float(x) for x in q]))

    def freeze_raw(self):
        self.q_cmd = vec(self.r, Q_KEY)
        self.r.set(GOAL_KEY, json.dumps([float(x) for x in self.q_cmd]))

    def move(self, p1, yaw1, speed, detect_dir=None, thresh=3.0, yaw_speed=0.8, detect_below_z=None, fmax=25.0):
        """Goal along a straight line from the commanded pose to p1, the hand turned about the vertical to yaw1
        (radians, relative to its start), at speed. detect_dir: stop when the force along it rises `thresh` over
        its rolling baseline; returns {hit, wrench change at the touch, baseline} (the goal frozen at the arm)."""
        F, _ = fk_jac(self.q_cmd)
        p0, R0 = F[:3, 3].copy(), F[:3, :3].copy()
        yaw0 = self.yaw
        dist = float(np.linalg.norm(p1 - p0))
        T = max(dist / speed, abs(yaw1 - yaw0) / yaw_speed, 0.05)
        hist, t0 = [], time.monotonic()
        nxt = t0
        RAMP = 0.3  # s: the speed ramps up over this (a step start read as a 3.3 N touch, 2026-11-19 trials L, L2)
        T += RAMP / 2
        while True:
            t = time.monotonic() - t0
            s = min((t * t / (2 * RAMP) if t < RAMP else t - RAMP / 2) / (T - RAMP / 2), 1.0)
            w = self.wrench()
            if np.abs(w[:3]).max() > fmax:
                self.freeze()
                return {"hit": True, "abort": True, "w": w.tolist()}
            if detect_dir is not None:
                f_al = float(w[:3] @ detect_dir)
                hist.append((t, w))
                old = [x for (tt, x) in hist if t - 0.35 <= tt <= t - 0.1]
                low = detect_below_z is None or fk_jac(self.q_cmd)[0][2, 3] < detect_below_z
                if t > RAMP + 0.45 and old and low:  # the baseline window wholly after the ramp
                    base = np.median(np.array(old), axis=0)
                    if f_al - float(base[:3] @ detect_dir) > thresh:
                        self.freeze()
                        time.sleep(0.05)  # the press goes on ~40 ms (the arm behind its goal): read it then
                        dw = np.mean([self.wrench() for _ in range(10)], axis=0) - base
                        return {"hit": True, "abort": False, "dw": dw.tolist(), "base": base.tolist()}
            if s >= 1.0 and (detect_dir is None or t > T + 0.4):
                break
            p = p0 + (p1 - p0) * s
            yaw = yaw0 + (yaw1 - yaw0) * s
            Rt = rz(yaw - yaw0) @ R0
            Fc, J = fk_jac(self.q_cmd)
            e_p = p - Fc[:3, 3]
            Rc = Fc[:3, :3]
            e_r = 0.5 * sum(np.cross(Rc[:, i], Rt[:, i]) for i in range(3))
            k = min(t / RAMP, 1.0) * (s < 1) / (T - RAMP / 2)
            v = np.r_[(p1 - p0) * k + 20.0 * e_p, np.array([0, 0, (yaw1 - yaw0) * k]) + 5.0 * e_r]
            self.q_cmd = np.clip(self.q_cmd + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), v) * self.dt,
                                 LIMITS[:, 0], LIMITS[:, 1])  # fmt: skip
            self.put(self.q_cmd)
            nxt += self.dt
            sl = nxt - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                nxt = time.monotonic()
        self.yaw = yaw1
        return {"hit": False}

    def freeze(self):
        self.freeze_raw()

    def settle(self, max_s=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < max_s and np.abs(vec(self.r, DQ_KEY)).max() > 0.005:
            time.sleep(0.01)
        return time.monotonic() - t0

    def gripper(self, mode, width, speed, force, timeout=5.0):
        """As the onboard server's robot_io._gripper_command: busy until the driver reports a result."""
        new = {f"{G}::desired_width": str(min(max(width, 0.0), 0.08)), f"{G}::desired_speed": str(min(max(speed, 0.01), 0.1)),
               f"{G}::desired_force": str(min(max(force, 0.1), 70.0)), f"{G}::mode": mode}  # fmt: skip
        if mode == "g":
            self.r.set(f"{G}::grasp_success", "pending")
        self.r.set(f"{G}::result", "")
        self.r.set(f"{G}::busy", "1")
        for k, v in new.items():
            self.r.set(k, v)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if (self.r.get(f"{G}::busy") or b"").decode() == "0":
                break
            time.sleep(0.01)
        return {"result": (self.r.get(f"{G}::result") or b"").decode(), "width": float(self.r.get(f"{G}::current_width")),
                "s": round(time.monotonic() - t0, 3)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counter", type=float, required=True, help="the counter's height, base frame (m)")
    ap.add_argument("--tips", type=float, default=0.148, help="fingertips from the flange (m)")
    ap.add_argument("--speed", type=float, default=0.04)
    ap.add_argument("--thresh", type=float, default=3.0)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--force", type=float, default=20.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = redis.Redis()
    if (r.get(CTL_KEY) or b"").decode() != "joint_controller" or np.abs(vec(r, DQ_KEY)).max() > 0.01:
        sys.exit("refused: not on joint_controller, or the arm is moving")
    arm = Arm(r)
    arm.yaw = 0.0
    arm.BOX = (0.30, 0.70, -0.25, 0.25, a.counter + a.tips - 0.007)
    F = arm.flange()
    if F[2, 2] > -0.97:
        sys.exit("refused: the hand isn't pointing down")
    start = F[:3, 3].copy()
    arm.note("start", flange=start.round(4).tolist(), tips_z=round(float(start[2] - a.tips), 4))
    down = np.array([0.0, 0.0, -1.0])
    floor_flange_z = a.counter + a.tips - 0.006  # never commanded lower than 6 mm into the counter
    result = {"ok": False}
    last_shift, tried_other = None, False
    for attempt in range(1, a.tries + 1):
        F = fk_jac(arm.q_cmd)[0]
        p = F[:3, 3]
        h = arm.move(np.array([p[0], p[1], floor_flange_z]), arm.yaw, a.speed, detect_dir=down, thresh=a.thresh,
                     detect_below_z=a.counter + a.tips + 0.035)  # touches count only within 3.5 cm of the counter
        if not h["hit"] or h.get("abort"):
            arm.note("no touch" if not h["hit"] else "force abort", attempt=attempt)
            break
        Fh = arm.flange()
        tips_z = float(Fh[2, 3] - a.tips)
        dw = np.array(h["dw"])
        dfz = -dw[2]  # pressing down reads as -z
        off = np.array([-dw[4], dw[3]]) / dw[2] if abs(dw[2]) > 1.0 else np.zeros(2)  # (x, y) of the touch, from the twist
        above = tips_z - a.counter
        arm.note("touch", attempt=attempt, tips_above_counter_mm=round(above * 1000, 1), push_n=round(dfz, 2),
                 twist_nm=[round(dw[3], 3), round(dw[4], 3)], touch_offset_mm=(off * 1000).round(1).tolist(),
                 hand_xy=Fh[:2, 3].round(4).tolist(), yaw_deg=round(np.degrees(arm.yaw), 1))
        up = Fh[:3, 3] + np.array([0, 0, 0.015])
        if above > 0.004:  # on top of something: correct and try again
            # Which finger: the twist's sign along the fingers' closing axis (its size is unreliable: Franka's moment
            # estimate is off by ~1 N m against a 4 N touch, 2026-11-19 trial L3 read 18 mm for 39 and 391 mm along x).
            # How far: the finger's own place, FINGER_M from the hand's axis.
            closing = rz(arm.yaw) @ np.array([0.0, 1.0, 0.0])  # at R_DOWN the fingers close along base y
            side = float(off @ closing[:2])
            arm.move(up, arm.yaw, 0.04)
            if abs(side) > 0.006:
                # the twist's sign proved no better than a guess (trials L4 and R read the same sign): try that finger's
                # side; if the fingers then close on nothing, the other side (below)
                last_shift = closing * np.sign(side) * FINGER_M
                tgt = up + last_shift
                arm.note("shift toward the finger that touched", side_mm=round(side * 1000, 1),
                         by_mm=(closing * np.sign(side) * FINGER_M * 1000).round(1).tolist())
                arm.move(tgt, arm.yaw, 0.04)
            else:
                arm.note("turn the wrist 90 deg (touched centred but high: lying along it)", side_mm=round(side * 1000, 1))
                arm.move(up, arm.yaw + np.pi / 2 * (1 if arm.yaw <= 0 else -1), 0.04)
            arm.settle(0.6)
            continue
        # at the counter: the fingers are around something (or nothing)
        # off the press first (the fingers still around it, not pushing on the counter), so the baseline has no press in
        # it (trial L4 counted a 4.6 N press as 11.4 N of "weight")
        Fh = fk_jac(arm.q_cmd)[0]
        arm.move(arm.flange()[:3, 3] + np.array([0, 0, 0.003]), arm.yaw, 0.02)
        arm.settle(0.5)
        time.sleep(0.2)
        w_before = np.mean([arm.wrench() for _ in range(25)], axis=0)
        arm.note("baseline off the press", fz_n=round(float(w_before[2]), 3))
        g = arm.gripper("g", 0.0, 0.05, a.force)
        arm.note("grasp", **g)
        if g["width"] < 0.004:
            arm.gripper("m", 0.08, 0.05, a.force)
            if last_shift is not None and not tried_other:  # the object was under the other finger: go there
                tried_other = True
                F = fk_jac(arm.q_cmd)[0]
                up = F[:3, 3] + np.array([0, 0, 0.015])
                arm.move(up, arm.yaw, 0.04)
                arm.note("closed on nothing: the other finger's side", by_mm=(-2 * last_shift * 1000).round(1).tolist())
                arm.move(up - 2 * last_shift, arm.yaw, 0.04)
                arm.settle(0.6)
                continue
            arm.note("closed on nothing")
            result = {"ok": False, "reason": "closed on nothing", "attempts": attempt}
            break
        F = fk_jac(arm.q_cmd)[0]
        arm.move(F[:3, 3] + np.array([0, 0, 0.02]), arm.yaw, 0.04)
        arm.settle(1.0)
        time.sleep(0.3)
        w_up = np.mean([arm.wrench() for _ in range(50)], axis=0)
        dz = float(w_up[2] - w_before[2])
        held = dz > 0.4
        arm.note("felt the weight" if held else "no weight", dfz_n=round(dz, 3), grams=round(dz / 9.81 * 1000))
        result = {"ok": held, "reason": "held by feel" if held else "fingers on something but no weight",
                  "attempts": attempt, "width_mm": round(g["width"] * 1000, 1), "weight_n": round(dz, 3),
                  "final_hand_xy": arm.flange()[:2, 3].round(4).tolist(), "yaw_deg": round(np.degrees(arm.yaw), 1)}
        # put it back: down 2 cm, open, up
        F = fk_jac(arm.q_cmd)[0]
        arm.move(F[:3, 3] - np.array([0, 0, 0.018]), arm.yaw, 0.03)
        arm.gripper("m", 0.08, 0.05, a.force)
        break
    result["seconds"] = round(arm.now(), 2)
    F = fk_jac(arm.q_cmd)[0]
    arm.move(np.array([F[0, 3], F[1, 3], start[2]]), arm.yaw, 0.04)  # back up to the start height
    arm.note("done", **result)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"result": result, "log": arm.log}, fh, indent=1)


if __name__ == "__main__":
    main()
