"""Blind touch search and grasp on the robot computer (2026-11-19, arm-probe): no camera at all. The fingers closed
into one narrow probe, the hand pecks down along rows over a patch of the counter; where a peck stops above the
counter, something is there. Four pecks around it give which way it lies; then the fingers open, turn across it, go
down around it, close; a width says held, a micro-lift feels the weight; it is put back.

Pecks are by position, not force: each goes to a goal 5 mm into the counter and the arm's measured height after it
says what stopped it (a light object slides sideways under a push but not down into the counter). MOVES THE ARM AND
THE GRIPPER: feel_grasp.py's rules (no laptop client, joint_controller, still, a clear patch but for the object),
and its test box.

    python feel_search.py --counter 0.471 [--rows 0.36 0.44 0.52] [--y -0.12 0.12] [--step 0.015] [--out f.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import redis

from feel_grasp import Arm, CTL_KEY, DQ_KEY, fk_jac, rz, vec

TRAVEL = 0.04  # fingertips this far over the counter between pecks (a spoon's bowl is ~3 cm)
INTO = 0.005  # a peck's goal: this far into the counter
HIT = 0.004  # stopped this far above the counter: something is there


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counter", type=float, required=True)
    ap.add_argument("--tips", type=float, default=0.148)
    ap.add_argument("--rows", type=float, nargs="+", default=[0.36, 0.44, 0.52], help="x of each row (base frame, m)")
    ap.add_argument("--y", type=float, nargs=2, default=[-0.12, 0.12])
    ap.add_argument("--step", type=float, default=0.015)
    ap.add_argument("--peck-speed", type=float, default=0.08)
    ap.add_argument("--travel-speed", type=float, default=0.10)
    ap.add_argument("--force", type=float, default=20.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = redis.Redis()
    if (r.get(CTL_KEY) or b"").decode() != "joint_controller" or np.abs(vec(r, DQ_KEY)).max() > 0.01:
        sys.exit("refused: not on joint_controller, or the arm is moving")
    arm = Arm(r)
    arm.yaw = 0.0
    if arm.flange()[2, 2] > -0.97:
        sys.exit("refused: the hand isn't pointing down")
    arm.BOX = (0.30, 0.70, -0.25, 0.25, a.counter + a.tips - 0.007)
    z_travel = a.counter + TRAVEL + a.tips  # flange heights
    z_peck = a.counter - INTO + a.tips
    pecks = []

    def go(x, y, yaw=None):
        arm.move(np.array([x, y, z_travel]), arm.yaw if yaw is None else yaw, a.travel_speed)

    def peck(x, y):
        go(x, y)
        arm.move(np.array([x, y, z_peck]), arm.yaw, a.peck_speed, fmax=12.0)  # a press over 12 N freezes it
        time.sleep(0.15)
        arm.settle(0.4)
        tips = float(arm.flange()[2, 3] - a.tips)
        above = tips - a.counter
        arm.freeze()  # stop pushing
        hit = above > HIT
        pecks.append({"t": round(arm.now(), 2), "x": round(x, 4), "y": round(y, 4), "above_mm": round(above * 1000, 1), "hit": hit})
        print(json.dumps(pecks[-1]), flush=True)
        arm.move(np.array([x, y, z_travel]), arm.yaw, a.peck_speed)
        return hit, above

    start = arm.flange()[:3, 3]
    arm.note("start", flange=start.round(4).tolist())
    g = arm.gripper("m", 0.0, 0.1, a.force)  # the fingers closed: one narrow probe
    arm.note("probe closed", **g)
    found = None
    ys = np.arange(a.y[0], a.y[1] + 1e-9, a.step)
    for i, x in enumerate(a.rows):
        for y in (ys if i % 2 == 0 else ys[::-1]):  # back and forth
            hit, above = peck(float(x), float(y))
            if hit:
                found = (float(x), float(y), above)
                break
        if found:
            break
    result = {"ok": False, "pecks": len(pecks)}
    if not found:
        arm.note("searched the patch: nothing found")
        result["reason"] = "nothing found"
    else:
        x, y, above = found
        arm.note("found something", x=x, y=y, above_mm=round(above * 1000, 1), search_s=round(arm.now(), 1))
        # which way it lies: pecks around it
        around = []
        for dx, dy in ((0.015, 0), (-0.015, 0), (0, 0.015), (0, -0.015)):
            h, ab = peck(x + dx, y + dy)
            around.append((dx, dy, h))
        hits_x = sum(1 for dx, dy, h in around if h and dx != 0)
        hits_y = sum(1 for dx, dy, h in around if h and dy != 0)
        # the fingers close along base y at yaw 0: across an object lying along x
        yaw = 0.0 if hits_x >= hits_y else np.pi / 2
        pts = [(x, y)] + [(x + dx, y + dy) for dx, dy, h in around if h]
        cx, cy = np.mean(pts, axis=0)
        arm.note("lies along", axis="x (toward the robot)" if yaw == 0 else "y (left-right)", hits_x=hits_x, hits_y=hits_y,
                 grasp_at=[round(cx, 4), round(cy, 4)])
        # grasp: open in the air, turn, down around it
        go(cx, cy)
        arm.move(np.array([cx, cy, z_travel]), yaw, a.travel_speed)
        arm.gripper("m", 0.08, 0.1, a.force)
        arm.move(np.array([cx, cy, z_peck]), arm.yaw, a.peck_speed, fmax=12.0)
        time.sleep(0.15)
        arm.settle(0.4)
        above = float(arm.flange()[2, 3] - a.tips) - a.counter
        arm.freeze()
        arm.note("down around it", above_mm=round(above * 1000, 1))
        if above > HIT:
            arm.note("landed on it with the fingers open: not around it")
            result["reason"] = "landed on it, fingers open"
        else:
            F = arm.flange()
            arm.move(F[:3, 3] + np.array([0, 0, 0.003]), arm.yaw, 0.02)
            arm.settle(0.5)
            time.sleep(0.2)
            w0 = np.mean([arm.wrench() for _ in range(25)], axis=0)
            gg = arm.gripper("g", 0.0, 0.1, a.force)
            arm.note("grasp", **gg)
            if gg["width"] < 0.004:
                arm.gripper("m", 0.08, 0.1, a.force)
                result["reason"] = "closed on nothing"
            else:
                F = fk_jac(arm.q_cmd)[0]
                arm.move(F[:3, 3] + np.array([0, 0, 0.02]), arm.yaw, 0.04)
                arm.settle(1.0)
                time.sleep(0.3)
                w1 = np.mean([arm.wrench() for _ in range(50)], axis=0)
                dz = float(w1[2] - w0[2])
                arm.note("felt the weight" if dz > 0.4 else "no weight", dfz_n=round(dz, 3), grams=round(dz / 9.81 * 1000))
                result.update({"ok": dz > 0.4, "reason": "held by feel" if dz > 0.4 else "something in the fingers, no weight",
                               "width_mm": round(gg["width"] * 1000, 1), "weight_n": round(dz, 3)})
                F = fk_jac(arm.q_cmd)[0]
                arm.move(F[:3, 3] - np.array([0, 0, 0.018]), arm.yaw, 0.03)
                arm.gripper("m", 0.08, 0.1, a.force)
            result.update({"grasp_at": [round(cx, 4), round(cy, 4)], "yaw_deg": round(np.degrees(yaw), 1)})
    result["seconds"] = round(arm.now(), 2)
    F = fk_jac(arm.q_cmd)[0]
    arm.move(np.array([F[0, 3], F[1, 3], z_travel]), arm.yaw, a.travel_speed)
    arm.note("done", **result)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"result": result, "pecks": pecks, "log": arm.log}, fh, indent=1)


if __name__ == "__main__":
    main()
