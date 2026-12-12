"""Press a button on a flat panel (the induction cooktop's touch buttons): find it, close the fingers into one
fingertip, hover over it, look again from close above, press down until the panel pushes back (the arm's force
estimate, or the arm held back), hold, and lift off. Saves the panel before and after, for the agent's check that
the press registered (the cooktop's display); this skill does not judge that.

Arm only: the agent parks the base with the cooktop in reach first.
"""

import numpy as np

import cookkit as K

HOVER_M = 0.06  # the fingertips this far above the button before pressing
OVERSHOOT_M = 0.015  # press at most this far past where the button was seen
PICKS = ("best", "left", "right", "near", "far")


def button_point(robot, query, pick, obs, prior=None):
    """The button's point on the panel (odom) and its detection, or (None, why). On black glass the depth is often
    missing: the point is then the ray through the box's centre met with the panel's plane (the depth around the box)."""
    for cam_name in ("wrist", "pole"):
        cam = obs["cameras"].get(cam_name)
        if cam is None or cam.get("depth") is None:
            continue
        dets = robot.detect(cam["rgb"], [query], model="grounding-dino", threshold=0.2)
        if not dets:
            robot.log("button", cam_name, "nothing for", query)
            continue
        xyz = K.cloud(cam)
        cands = []
        for d in dets:
            x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            w, h = max(4, x1 - x0), max(4, y1 - y0)
            box = np.zeros(cam["depth"].shape, bool)
            box[max(0, y0):y1, max(0, x0):x1] = True
            ring = np.zeros_like(box)
            ring[max(0, int(v - 2 * h)):int(v + 2 * h), max(0, int(u - 2 * w)):int(u + 2 * w)] = True
            valid = (cam["depth"] > 0.05) & (cam["depth"] < 1.5)
            inside = xyz[box & valid]
            if len(inside) >= 20:
                pt = np.median(inside, axis=0)
                how = "depth"
            else:
                around = xyz[ring & valid]
                if len(around) < 40:
                    continue
                n, c = K.fit_plane(around)
                o, dr = K.pixel_ray(cam, u, v)
                den = float(np.dot(dr, n))
                if abs(den) < 1e-3:
                    continue
                pt = o + dr * float(np.dot(c - o, n)) / den
                how = "plane"
            cands.append({"point": pt, "score": float(d["score"]), "box": d["box"], "u": u, "camera": cam_name, "how": how})
        if not cands:
            continue
        if prior is not None:
            best = min(cands, key=lambda c: np.linalg.norm(c["point"][:2] - prior[:2]))
        elif pick == "left":  # the robot's left: +y in odom
            best = max(cands, key=lambda c: c["point"][1])
        elif pick == "right":
            best = min(cands, key=lambda c: c["point"][1])
        elif pick == "near":
            best = min(cands, key=lambda c: c["point"][0])
        elif pick == "far":
            best = max(cands, key=lambda c: c["point"][0])
        else:
            best = max(cands, key=lambda c: c["score"])
        robot.log("button", query, cam_name, "candidates", len(cands), "chose", np.round(best["point"], 4).tolist(),
                  best["how"], round(best["score"], 2))
        return best, ""
    return None, f"no {query!r} found by the wrist or pole camera"


def crop(cam, point, half=60):
    """The wrist image around where `point` projects (for before/after)."""
    T = np.linalg.inv(cam["cam_to_odom"])
    q = T[:3, :3] @ point + T[:3, 3]
    if q[2] <= 0:
        return cam["rgb"]
    u = int(cam["K"][0, 0] * q[0] / q[2] + cam["K"][0, 2])
    v = int(cam["K"][1, 1] * q[1] / q[2] + cam["K"][1, 2])
    H, W = cam["rgb"].shape[:2]
    return cam["rgb"][max(0, v - half):min(H, v + half), max(0, u - half):min(W, u + half)]


def run(robot, button="power button", pick="best", force_n=8.0, hold_s=0.4, presses=1):
    pick = str(pick).lower()
    if pick not in PICKS:
        return {"ok": False, "reason": f"pick must be one of {PICKS}"}
    obs = K.look(robot, tag="before")
    found, why = button_point(robot, button, pick, obs)
    if found is None:
        return {"ok": False, "reason": why}
    point = found["point"]
    # one fingertip: the fingers closed, the hand straight down
    K.open_hand(robot, 0.0)
    R = K.near_turn(robot, K.down_frame([1.0, 0.0, 0.0]))
    hover = K.flange_for(R, point + [0, 0, HOVER_M], K.TIPS)
    up = K.flange(robot)
    up[2, 3] = max(up[2, 3], hover[2, 3] + 0.05)
    K.move(robot, up, 0, label="clear")
    p = K.move(robot, hover, 0, label="hover")
    if not p["reached"]:
        return {"ok": False, "reason": "could not get over the button: out of reach from here", "point": point.tolist()}
    close = K.look(robot, ("wrist",), tag="hover")
    again, _ = button_point(robot, button, pick, close, prior=point)
    if again is not None and np.linalg.norm(again["point"][:2] - point[:2]) < 0.04:
        point = again["point"]
        robot.log("button refined from close", np.round(point, 4).tolist())
        p = K.move(robot, K.flange_for(R, point + [0, 0, HOVER_M], K.TIPS), 0, label="hover2")
    before = crop(close["cameras"]["wrist"], point)
    robot.save_image("button_before", before)
    results = []
    for k in range(int(presses)):
        p, travelled, how = K.press_along(robot, [0, 0, -1], HOVER_M + OVERSHOOT_M, force_n, step_m=0.002, g=0, label=f"press{k}")
        tip_z = float(np.array(p["flange_pose_odom"])[2, 3] - K.TIPS)
        results.append({"how": how, "travelled_m": round(travelled, 4), "tip_z": round(tip_z, 4)})
        if how != "travel":
            K.hold(robot, hold_s, 0)
        K.move(robot, K.flange_for(R, point + [0, 0, HOVER_M], K.TIPS), 0, label="off")
        if how == "travel":
            break
    after_obs = K.look(robot, ("wrist", "pole"), tag="after")
    robot.save_image("button_after", crop(after_obs["cameras"]["wrist"], point))
    lift = K.flange(robot)
    lift[2, 3] += 0.08
    K.move(robot, lift, 0, label="away")
    touched = all(r["how"] != "travel" for r in results)
    return {"ok": touched, "reason": "pressed" if touched else "never met the panel (the button's height was wrong?)",
            "point": [round(float(v), 4) for v in point], "presses": results, "seen_by": found["camera"],
            "located_by": found["how"]}
