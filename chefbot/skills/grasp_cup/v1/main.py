"""Grasp an ingredient cup from the side (for pouring): find it, fit its round wall, come at it level from the robot's
side with the fingers closing across it, close on it with `force_n`, check it is held, and lift it a little.

A side grasp leaves the cup upright with its rim free, and turning the wrist (the flange's z) then tips it over to
one side: pour/cup_v1 does that. Returns the cup's size and where the hand holds it, for pour and set_down.

Arm only: the agent parks the base with the cup in reach first.
"""

import numpy as np

import cookkit as K

BACKOFF_M = 0.10  # the pre-grasp: the pads this far short of the cup's near wall
LIFT_M = 0.04
TABLE_CLEAR_M = 0.045  # the hand, level, needs the pads this far above the table (its body is ~4 cm each side)


def cup_geometry(robot, query, obs=None):
    finds = K.find(robot, query, obs)
    for f in finds:
        pts = f["points"]
        c, r, rms = K.fit_circle_xy(pts)
        if not (0.015 < r < 0.07 and rms < 0.4 * r and np.linalg.norm(c - np.median(pts[:, :2], axis=0)) < 0.06):
            spread = np.percentile(pts[:, :2], 95, axis=0) - np.percentile(pts[:, :2], 5, axis=0)
            c, r = np.median(pts[:, :2], axis=0), float(max(spread)) / 2
            robot.log("cup", "no clean circle: the points' median and half their spread", np.round(c, 3).tolist(), round(r, 3))
        table = K.surface_below(robot, c, obs, radius_m=r + 0.10, exclude_r=r + 0.015) if obs is not None else None
        bottom = f["bottom"] if table is None else max(table, f["bottom"] - 0.01)
        geo = {"center": [float(c[0]), float(c[1])], "radius": float(r), "top": f["top"], "bottom": float(bottom),
               "height": float(f["top"] - bottom), "camera": f["camera"], "score": f["score"]}
        robot.log("cup", query, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in geo.items()})
        return geo
    return None


FIT_R = 0.036  # fits=True: the planning radius at most this (a 7-7.5 cm can in the 7.8 cm hand; 2r + 4 mm within the 7.8 cm opening)


def run(robot, cup="cup", force_n=30.0, grasp_frac=0.5, checked=False, fits=False):
    """fits: the caller knows it fits the open hand (2026-12-09: a 7-7.5 cm tomato can, measured 5.8-18 cm across from
    a shiny can's depth): the width measurement doesn't reject it, and the grasp is confirmed by the fingers alone."""
    obs = K.look(robot, tag="cup")
    geo = cup_geometry(robot, cup, obs)
    if geo is None:
        return {"ok": False, "reason": f"no {cup!r} found by the wrist or pole camera"}
    if fits:
        geo["radius"] = min(geo["radius"], FIT_R)
    if not fits and geo["radius"] * 2 > K.OPEN_W - (.004 if checked else .008):
        return {"ok": False, "reason": f"the cup is {geo['radius'] * 200:.1f} cm across: wider than the open hand", "cup": geo}
    base = np.array(robot.proprio()["base_pose_odom"][:2])
    c = np.array(geo["center"])
    a = np.r_[K.unit(c - base), 0.0]  # level, from the robot toward the cup
    R = K.near_turn(robot, K.hand_frame(a, np.cross([0.0, 0.0, 1.0], a)))
    zg = max(geo["bottom"] + grasp_frac * geo["height"], geo["bottom"] + TABLE_CLEAR_M)
    zg = min(zg, geo["top"] - 0.01)
    target = np.array([c[0], c[1], zg])
    pre = K.flange_for(R, target - (geo["radius"] + BACKOFF_M) * a)
    opened = K.open_hand(robot)
    if checked:
        for _ in range(20):
            if opened["gripper_width_m"] >= 2 * geo["radius"] + .004:
                break
            opened = K.hold(robot, .2, 0)
    if checked and opened["gripper_width_m"] < 2 * geo["radius"] + .004:
        return {"ok": False, "reason": "opening too narrow for the can"}
    up = K.flange(robot)
    up[2, 3] = max(up[2, 3], pre[2, 3] + 0.05)
    clear = K.move(robot, up, 0, label="clear")
    if checked and not clear["reached"]:
        return {"ok": False, "reason": "clearance waypoint unreached"}
    p = K.move(robot, pre, 0, label="pregrasp")
    if not p["reached"]:
        return {"ok": False, "reason": "could not reach the pre-grasp beside the cup: out of reach from here", "cup": geo}
    seen = K.look(robot, ("wrist",), tag="pregrasp")
    again = cup_geometry(robot, cup, seen)
    if again is not None and again["camera"] == "wrist" and np.linalg.norm(np.array(again["center"]) - c) < 0.04:
        c = np.array(again["center"])
        target[:2] = c
        geo.update({k: again[k] for k in ("center", "radius")})
        if fits:
            geo["radius"] = min(geo["radius"], FIT_R)
        robot.log("cup refined from close", np.round(target, 4).tolist())
    goal = K.flange_for(R, target)
    reached = K.follow(robot, K.lerp_poses(K.flange(robot), goal, 45), 0)
    if checked and not reached["reached"]:
        return {"ok": False, "reason": "can approach incomplete"}
    if checked:
        # The open result can still be in telemetry when the squeeze is issued.
        # Keep the grasp command active throughout settling.
        robot.gripper_grasp(force_n)
        for _ in range(25):
            p = K.hold(robot, .2, 1)
            status = p.get("gripper_status") or {}
            if p["gripper_closed_cmd"] and not status.get("busy", True) and status.get("result") in (
                    "held", "empty", "failed", "refused"):
                break
    else:
        p = K.grasp(robot, force_n)
    width = float(p["gripper_width_m"])
    if checked:
        status = p.get("gripper_status") or {}
        off = (not .05 < width < K.OPEN_W - .001) if fits else abs(width - 2 * geo["radius"]) > .012
        if status.get("busy", True) or status.get("result") != "held" or off:
            return {"ok": False, "reason": "can grasp unconfirmed", "width_m": width}
        if fits:
            geo["radius"] = width / 2  # the fingers' measure of it
    if width < K.EMPTY_W or (p.get("gripper_status") or {}).get("result") == "empty":
        K.open_hand(robot)
        K.move(robot, pre, 0, label="back")
        return {"ok": False, "reason": f"closed on nothing (width {width * 1000:.0f} mm)", "cup": geo}
    p = K.lift(robot, LIFT_M, 1)
    if checked and not p["reached"]:
        return {"ok": False, "reason": "can lift incomplete"}
    K.look(robot, ("wrist", "pole"), tag="held")
    robot.log("held", "width", round(width, 4), "expected", round(2 * geo["radius"], 4))
    bx, by, byaw = robot.proprio()["base_pose_odom"]
    rel = K.planar(bx, by, byaw)
    spot = np.linalg.inv(rel) @ np.r_[c[0], c[1], geo["bottom"], 1.0]  # where it stood, from the robot (forward, left)
    return {"ok": True, "reason": f"holding the cup ({width * 1000:.0f} mm across)", "width_m": round(width, 4),
            "spot_forward_m": round(float(spot[0]), 4), "spot_left_m": round(float(spot[1]), 4),
            "cup": {"radius": round(geo["radius"], 4), "height": round(geo["height"], 4),
                    "grasp_below_top_m": round(geo["top"] - zg, 4), "grasp_above_bottom_m": round(zg - geo["bottom"], 4)}}
