"""Pick up the rack spoon, stir the observed pan and return the spoon to its recorded pose."""
import numpy as np
import cookkit as K
import json
import spoon as utensil

LIFT_M = utensil.LIFT_M
STEP_M = .005
FLOOR_TOUCH_N = 4.
WALL_CLEAR_M = .035


def run(robot, spoon="slotted spoon", pan="pan", revolutions=3, radius_frac=.6, lean_deg=20., drip_s=2.,
        grasp_from_end_m=.06, force_n=50., max_push_n=30., grasp=None):
    if isinstance(grasp, str):
        grasp = json.loads(grasp) if grasp else None
    if not 1 <= revolutions <= 20 or not 0 < radius_frac < 1 or not 0 < lean_deg < 60:
        return {"ok": False, "reason": "invalid stir geometry"}
    # Acquire the pan in the wide view before the arm and spoon occlude the rack.
    rim = K.find_pan(robot, pan, K.look(robot, ("pole",), tag="pan_station"))
    if rim is None or rim["radius"] < WALL_CLEAR_M + .02:
        return {"ok": False, "reason": "pan not located from station", "grasp": grasp}
    robot.log("pan rim", rim)
    if grasp is None:
        got = utensil.pickup(robot, spoon, grasp_from_end_m, force_n)
        if got.get("retry") and not got["ok"]:
            got = utensil.pickup(robot, spoon, grasp_from_end_m, force_n)
        if not got["ok"]:
            return got
        grasp = got["grasp"]
    if not utensil.held(robot.proprio()):
        return {"ok": False, "reason": "confirmed spoon grip required", "grasp": grasp}
    F_held = np.asarray(grasp["rest_pose"])
    tip_f, dir_f, close_f = (np.asarray(grasp[k]) for k in ("tip_f", "dir_f", "close_f"))
    # 2. bowl down over the pan's centre, leaning back toward the robot
    base_yaw = robot.proprio()["base_pose_odom"][2]
    fwd = np.array([np.cos(base_yaw), np.sin(base_yaw), 0.0])
    lean = np.deg2rad(float(lean_deg))
    d = K.unit([0, 0, -np.cos(lean)] + np.sin(lean) * fwd)  # handle -> bowl: down, the bowl ahead of the handle
    h = K.unit(np.cross(d, [0.0, 0.0, 1.0]))  # the closing direction: horizontal, across the lean
    if np.dot(h, K.closing_dir(F_held[:3, :3])) < 0:
        h = -h
    cf = K.unit(close_f - np.dot(close_f, dir_f) * dir_f)
    A = np.column_stack([d, h, np.cross(d, h)])  # where the spoon's direction and the closing direction should point
    B = np.column_stack([dir_f, cf, np.cross(dir_f, cf)])  # the same two in the flange's frame
    R_stir = A @ B.T
    if grasp.get("rack_match") or spoon == "slotted spoon":
        # The long pasta server fits over this cooktop with the wrist rolled
        # a quarter turn about the spoon. Its tip position and lean stay fixed.
        R_stir = K.turn(d, -np.pi / 2) @ R_stir

    def at_tip(tip_point):
        return K.pose(R_stir, np.asarray(tip_point, float) - R_stir @ tip_f)

    c = np.array(rim["center"][:2])
    above = np.r_[c, rim["top"] + 0.08]
    p = K.move(robot, at_tip(above), 1, label="spoon_over_pan")
    if not p["reached"]:
        return {"ok": False, "reason": "pan approach unreachable", "reset": utensil.put_back(robot, grasp), "grasp": grasp}

    # 3. the pan's bottom: lower the tip at the centre until it touches
    unloaded = K.baseline_force(robot)
    p, travelled, how = K.press_along(robot, [0, 0, -1], 0.20, FLOOR_TOUCH_N, step_m=0.003, g=1, label="floor")
    tip_now = (np.array(p["flange_pose_odom"]) @ np.r_[tip_f, 1.0])[:3]
    floor = float(tip_now[2]) if how != "travel" else rim["top"] - 0.04
    robot.log("pan floor", round(floor, 4), how)
    z = floor
    r = max(0.02, min(float(radius_frac) * rim["radius"], rim["radius"] - WALL_CLEAR_M))
    pushes, loads = [], []
    issue = None
    if unloaded is None or how == "travel":
        issue = "pan contact could not be measured"

    for k in range(int(revolutions)):
        if issue:
            break
        angles = np.linspace(0, 2 * np.pi, max(24, int(2 * np.pi * r / STEP_M)))
        peak, samples = 0., []
        for start in range(0, len(angles), 4):
            poses = [at_tip([c[0] + r * np.cos(a), c[1] + r * np.sin(a), z])
                     for a in angles[start:start + 4]]
            K.follow(robot, poses, 1, settle=False)
            state, f = K.force(robot)
            if not utensil.held(state):
                return {"ok": False, "reason": "spoon grip lost during stirring",
                        "reset": utensil.recover(robot, grasp, spoon), "grasp": grasp}
            if f is None or not np.all(np.isfinite(f)):
                issue = "wrist force unavailable during stirring"
                break
            load = float(f[2] - unloaded[2])
            samples.append(load)
            if load > 12.:
                issue = "vertical spoon load exceeded 12 N"
                break
            correction = np.clip(.0004 * (load - FLOOR_TOUCH_N), -.0015, .0015)
            z = float(np.clip(z + correction, floor - .010, floor + .008))
            peak = max(peak, float(np.hypot(f[0], f[1])))
        pushes.append(peak)
        if samples:
            loads.append(float(np.mean(samples)))
            robot.log("stir vertical load N (min, mean, max)", round(min(samples), 1),
                      round(loads[-1], 1), round(max(samples), 1))
        if peak > float(max_push_n):
            r = max(.02, .7 * r)
    stirred = K.look(robot, ("wrist", "pole"), tag="stirred")
    if "seat_after_lift_m" in grasp:
        grasp["seat_after_stir_m"] = utensil.seat_depth(stirred)

    # 5. out, drip, back to the rest
    if not K.move(robot, at_tip([c[0], c[1], rim["top"] + 0.06]), 1, label="out")["reached"]:
        return {"ok": False, "reason": "spoon did not clear pan", "grasp": grasp}
    K.hold(robot, float(drip_s), 1)
    reset = utensil.put_back(robot, grasp)
    return {"ok": reset["ok"] and issue is None, "reason": issue or reset["reason"], "vertical_load_mean_n": loads, "reset": reset, "radius_m": r, "floor_z": floor,
            "floor_found_by": how, "side_push_n": pushes, "spoon_length_m": grasp["length"], "grasp": grasp}
