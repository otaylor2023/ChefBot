"""Rack spoon pickup and return from a stationary base, using measured handle and tip geometry."""
from pathlib import Path

import cv2
import numpy as np
import cookkit as K

LIFT_M = .12


def held(state):
    status = state.get("gripper_status") or {}
    return (state["gripper_closed_cmd"] and status.get("result") == "held"
            and K.EMPTY_W <= state["gripper_width_m"] < K.OPEN_W - .005)


def rack_geometry(cam):
    """Match the observed slotted head and wrapped handle together; measure both ends anew."""
    if cam is None or cam.get("depth") is None:
        return None
    ref = cv2.imread(str(Path(__file__).with_name("rack_reference.png")), cv2.IMREAD_GRAYSCALE)
    gray = cv2.cvtColor(cam["rgb"], cv2.COLOR_RGB2GRAY)
    matches = []
    for scale in (.8, .9, 1., 1.1, 1.2):
        patch = cv2.resize(ref, None, fx=scale, fy=scale)
        if any(a > b for a, b in zip(patch.shape, gray.shape)):
            continue
        scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, score, _, origin = cv2.minMaxLoc(scores)
            matches.append((score, origin, scale))
            cv2.circle(scores, origin, patch.shape[0]//2, -1., -1)
    if not matches:
        return None
    score, origin, scale = max(matches)
    other = max((v for v, pos, _ in matches if np.linalg.norm(np.subtract(pos, origin)) > 24), default=0.)
    if score < .80 or score - other < .08:
        return None
    xyz = K.cloud(cam)
    def point(offset):
        u, v = np.rint(np.array(origin) + scale*np.array(offset)).astype(int)
        region = np.s_[v-1:v+2, u-1:u+2]
        depth = cam["depth"][region]
        valid = np.isfinite(depth) & (depth > .10) & (depth < 1.8)
        if valid.sum() < 5 or np.ptp(depth[valid]) > .045:
            return None
        return np.median(xyz[region][valid], axis=0)
    end, tip, grip = (point(offset) for offset in ((83, 41), (16, 12), (59, 32)))
    if any(p is None for p in (end, tip, grip)):
        return None
    length = np.linalg.norm(tip - end)
    axis = K.unit(tip - end)
    along = (grip - end) @ axis
    if not .18 < length < .44 or not .025 < along < .14 or np.linalg.norm(grip-end-along*axis) > .035:
        return None
    return {"end": end, "tip": tip, "axis": axis, "length": float(length), "grip": grip}


def find_spoon(robot, query, obs):
    rack = rack_geometry(obs["cameras"].get("pole"))
    if rack is not None:
        robot.log("slotted spoon on rack", rack["grip"].tolist(), rack["length"])
        return rack
    finds = K.find(robot, query, obs)
    # The detector sometimes labels the cookware handle as a spoon. Exclude
    # candidates that share their segmented pixels with the pan in the same view.
    pans = K.find(robot, "frying pan", obs)
    f = next((item for item in finds if not any(
        p["camera"] == item["camera"] and np.count_nonzero(p["mask"] & item["mask"])
        > .45 * np.count_nonzero(item["mask"]) for p in pans)), None)
    if f is None:
        return None
    pts = f["points"]
    c, axis = K.fit_line(pts)
    if abs(axis[2]) > 0.5:
        robot.log("spoon", "steeper than 30 deg: not lying in its rest?", np.round(axis, 3).tolist())
    t = (pts - c) @ axis
    lo, hi = np.percentile(t, 1), np.percentile(t, 99)
    side = np.cross([0.0, 0.0, 1.0], axis)
    side = side / max(np.linalg.norm(side), 1e-6)

    def width(a, b):
        sel = (t > a) & (t < b)
        if sel.sum() < 10:
            return 0.0
        w = (pts[sel] - c) @ side
        return float(np.percentile(w, 95) - np.percentile(w, 5))

    span = hi - lo
    w_lo, w_hi = width(lo, lo + 0.25 * span), width(hi - 0.25 * span, hi)
    if w_lo > w_hi:  # the bowl at the low end: make +axis point from the handle to the bowl
        axis, t, lo, hi = -axis, -t, -hi, -lo
        w_lo, w_hi = w_hi, w_lo
    end = c + lo * axis  # the handle's end
    tip = c + hi * axis  # the bowl's end
    robot.log("spoon", "length", round(span, 3), "handle end", np.round(end, 3).tolist(), "bowl end", np.round(tip, 3).tolist(),
              "widths", round(w_lo, 3), round(w_hi, 3))
    return {"axis": axis, "end": end, "tip": tip, "length": float(span), "points": pts, "t": t, "center": c}


def wrapped_grip(cam, expected, axis):
    """Center the pinch on the visible blue wrap at the selected rack handle."""
    hsv = cv2.cvtColor(cam["rgb"], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([85, 65, 15]), np.array([135, 255, 255]))
    xyz = K.cloud(cam)
    valid = (mask > 0) & (cam["depth"] > .08) & (cam["depth"] < .45)
    pts = xyz[valid]
    pts = pts[np.linalg.norm(pts - expected, axis=1) < .055]
    if len(pts) < 80:
        return None
    # Use the free end of the wrap, where the open fingers straddle the
    # overhang without having to descend through the rack.
    along = (pts - expected) @ axis
    section = pts[np.abs(along - np.percentile(along, 35)) < .009]
    if len(section) < 40:
        return None
    center = np.median(section, axis=0)
    center[2] = np.percentile(section[:, 2], 80) - .034
    return center


def seat_depth(obs):
    """Visible blue surface behind the pad midpoint within 25 mm of the grasp axis."""
    cam = obs["cameras"]["wrist"]
    hsv = cv2.cvtColor(cam["rgb"], cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, np.array([85, 65, 15]), np.array([135, 255, 255])) > 0
    xyz = K.cloud(cam)[blue & (cam["depth"] > .04) & (cam["depth"] < .35)]
    F = np.array(obs["proprio"]["flange_pose_odom"])
    local = (xyz - F[:3, 3]) @ F[:3, :3]
    band = local[np.linalg.norm(local[:, :2], axis=1) < .025, 2]
    return float(K.PADS - np.median(band)) if len(band) >= 80 else None


def pickup(robot, spoon="spoon", grasp_from_end_m=.06, force_n=50.):
    if robot.proprio()["gripper_closed_cmd"]:
        return {"ok": False, "reason": "pickup needs an empty open hand"}
    obs = K.look(robot, tag="spoon")
    sp = find_spoon(robot, spoon, obs)
    if sp is None:
        return {"ok": False, "reason": "spoon not located", "retry": True}
    # Root height is relative to the arm mounting plate. Floor objects are below it.
    if sp["end"][2] <= .08 or abs(sp["axis"][2]) > .5 or not .12 < sp["length"] < .50:
        return {"ok": False, "reason": "spoon outside supported tabletop pickup geometry"}
    # 1. grasp the handle from above, across it
    axis = sp["axis"]
    if "grip" in sp:
        gp = sp["grip"]
    else:
        g_t = float(np.percentile(sp["t"], 1)) + float(grasp_from_end_m)
        near = sp["points"][np.abs(sp["t"] - g_t) < 0.015]
        gp = sp["center"] + g_t * axis
        if len(near) >= 10:
            gp = np.median(near, axis=0)
    flat = K.unit([axis[0], axis[1], 0.0])
    down = K.down_frame(np.cross([0., 0., 1.], flat))
    R_grasp = down @ K.turn([0., 0., 1.], np.pi) if "grip" in sp else K.near_turn(robot, down)
    pre = K.flange_for(R_grasp, gp + [0, 0, 0.08])
    K.open_hand(robot)
    up = K.flange(robot)
    up[2, 3] = max(up[2, 3], pre[2, 3] + 0.03)
    if not K.move(robot, up, 0, label="clear")["reached"]:
        return {"ok": False, "reason": "clearance pose unreachable"}
    p = K.move(robot, pre, 0, label="pregrasp")
    if not p["reached"]:
        # The two finger orientations give the same pinch. Reorient above
        # the rack before descending if the first orientation is unreachable.
        R_grasp = R_grasp @ K.turn([0, 0, 1.], np.pi)
        pre = K.flange_for(R_grasp, gp + [0, 0, .08])
        p = K.move(robot, pre, 0, label="alternate_pregrasp")
    if not p["reached"]:
        return {"ok": False, "reason": "could not get over the spoon's handle: out of reach from here"}
    if "grip" in sp or spoon == "slotted spoon":
        close = K.look(robot, ("wrist",), tag="rack_handle_close")
        measured = wrapped_grip(close["cameras"]["wrist"], gp, flat)
        if measured is None:
            return {"ok": False, "reason": "wrist depth could not confirm wrapped handle"}
        else:
            robot.log("wrapped handle seated target", measured.tolist(), "initial target", gp.tolist())
            gp = measured
    F_grasp = K.flange_for(R_grasp, gp)
    if not K.follow(robot, K.lerp_poses(K.flange(robot), F_grasp, 20), 0)["reached"]:
        return {"ok": False, "reason": "handle approach fell short"}
    robot.gripper_grasp(force_n, .05)
    for _ in range(10):
        p = K.hold(robot, .35, 1)
        status = p.get("gripper_status") or {}
        if p["gripper_closed_cmd"] and not status.get("busy") and status.get("result") in ("held", "empty", "refused", "error"):
            break
    robot.log("spoon grip", p["gripper_width_m"], status)
    if not held(p):
        K.open_hand(robot)
        K.lift(robot, 0.08, 0)
        return {"ok": False, "reason": "closed on nothing at the spoon's handle", "retry": True}
    F_held = K.flange(robot)
    inv = np.linalg.inv(F_held)
    tip_f = (inv @ np.r_[sp["tip"], 1.0])[:3]  # the bowl's end, in the flange's frame (held rigidly from here)
    dir_f = K.unit(inv[:3, :3] @ axis)  # handle -> bowl, in the flange's frame
    close_f = inv[:3, :3] @ K.closing_dir(F_held[:3, :3])
    geometry = {"rest_pose": F_held.tolist(), "tip_f": tip_f.tolist(), "dir_f": dir_f.tolist(),
                "close_f": close_f.tolist(), "length": sp["length"], "rack_match": "grip" in sp}
    lifted = K.lift(robot, LIFT_M, 1, label="lift_spoon")
    if lifted["reached"] and held(lifted) and ("grip" in sp or spoon == "slotted spoon"):
        geometry["seat_after_lift_m"] = seat_depth(K.look(robot, ("wrist",), tag="seated_lift"))
    return {"ok": lifted["reached"] and held(lifted), "reason": "lift checked", "grasp": geometry}



def put_back(robot, grasp):
    if not held(robot.proprio()):
        return {"ok": False, "reason": "spoon grip lost", "retry": True}
    rest = np.array(grasp["rest_pose"], float)
    above = rest.copy()
    above[2, 3] += LIFT_M
    current = K.flange(robot)
    if np.dot(current[:3, 2], rest[:3, 2]) < .8:
        current[2, 3] += .08
    current[2, 3] = max(current[2, 3], above[2, 3])
    for target, label in ((current, "clear"), (above, "over_rack"), (rest, "in_rack")):
        p = K.move(robot, target, 1, label=label)
        if not p["reached"] or not held(p):
            return {"ok": False, "reason": label + " unconfirmed", "grasp": grasp}
    robot.gripper_move(K.OPEN_W, .05)
    for _ in range(12):
        opened = K.hold(robot, .25, 0)
        if opened["gripper_width_m"] >= .07:
            break
    else:
        return {"ok": False, "reason": "release unconfirmed"}
    clear = K.lift(robot, .08, 0)
    return {"ok": clear["reached"], "reason": "released at recorded rack pose"}


def recover(robot, original, spoon):
    """Regrasp a dropped tabletop spoon and place its tip and axis back at the rack."""
    p = robot.proprio()
    if held(p):
        return put_back(robot, original)
    status = p.get("gripper_status") or {}
    if p["gripper_closed_cmd"] and p["gripper_width_m"] >= K.EMPTY_W and status.get("result") != "empty":
        return {"ok": False, "reason": "grip uncertain; inspect before opening", "grasp": original}
    if p["gripper_closed_cmd"]:
        K.open_hand(robot)
    result = pickup(robot, spoon)
    if not result["ok"]:
        return result
    new = result["grasp"]
    old_pose, new_pose = (np.array(g["rest_pose"]) for g in (original, new))
    old_axis = old_pose[:3, :3] @ original["dir_f"]
    new_axis = new_pose[:3, :3] @ new["dir_f"]
    yaw = np.arctan2(old_axis[1], old_axis[0]) - np.arctan2(new_axis[1], new_axis[0])
    R = K.turn([0, 0, 1], yaw) @ new_pose[:3, :3]
    # Register the handle end nearest the grasp. The far tip can be partly occluded.
    def handle_end(g):
        return np.array(g["tip_f"]) - g["length"] * np.array(g["dir_f"])
    rack_end = (old_pose @ np.r_[handle_end(original), 1.])[:3]
    new["rest_pose"] = K.pose(R, rack_end - R @ handle_end(new)).tolist()
    return put_back(robot, new)
