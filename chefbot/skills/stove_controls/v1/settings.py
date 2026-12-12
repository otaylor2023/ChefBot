"""Relative burner adjustments from the agent's remembered setting."""
import numpy as np
import cookkit as K
from base_press import run as press
from ready_grasp import locate

LEVELS = ("OFF", "W1", "W2", "W3", *map(str, range(1, 10)))


DEGREES_PER_LEVEL = 270. / (len(LEVELS) - 1)


def degrees(level):
    return LEVELS.index(str(level).strip().upper()) * DEGREES_PER_LEVEL


def landmarks(robot, burner, camera, expected, tolerance=.055):
    result = locate(robot, camera, expected, tolerance=tolerance, burner=burner)
    if result is not None:
        return result
    for _ in range(3):
        reply = robot.request_review(f"Select the middle of the protruding handle on the {burner} burner knob.",
                                     ["point", "return"], cameras=(camera,))
        if reply["action"] != "point":
            break
        z = reply.get("depth_m")
        if z is not None and .08 < z < (1.5 if camera == "pole" else .5):
            front = np.array(reply["origin"]) + z * np.array(reply["direction"])
            if np.isfinite(front).all() and (expected is None or np.linalg.norm(front - expected) < tolerance):
                return K.look(robot, (camera,), tag="selected_handle"), front
    return None


def centered_handle(robot, at_target, burner, obs, front):
    for attempt in range(3):
        flange = np.asarray(obs["proprio"]["flange_pose_odom"])
        tips = (flange @ [0., 0., K.TIPS, 1.])[:3]
        axis = flange[:3, 2]
        axial = (front - tips) @ axis
        if .015 < axial < .065 and np.linalg.norm(front - tips - axial * axis) <= .005:
            return obs, front
        if attempt == 2 or not at_target(robot, "align_grip", obs, front)["ok"]:
            break
        # The camera moved with the hand. Confirm the physical handle is still
        # at the same odometry point before inserting from this new view.
        located = landmarks(robot, burner, "wrist", front, .012)
        if located is None:
            break
        obs, front = located
    return None


def grasp_roll(obs, front):
    """Fit the protruding handle's long axis in the fascia plane, modulo finger symmetry."""
    camera = obs["cameras"]["pole"]
    if camera.get("depth") is None:
        return None
    base = K.planar(*obs["proprio"]["base_pose_odom"])
    cloud = (K.cloud(camera) - front) @ base[:3, :3]
    y, z = cloud[:, :, 1], cloud[:, :, 2]
    face = (np.abs(cloud[:, :, 0]) < .005) & (y*y + z*z < .021**2)
    if face.sum() < 15:
        return None
    values, axes = np.linalg.eigh(np.cov(np.array([y[face], z[face]])))
    if values[-1] < max(.005**2, 3 * values[0]):
        return None
    # At OFF the handle is vertical. Orientation of a line has 180-degree symmetry.
    along_y, along_z = axes[:, -1]
    return float(np.degrees(np.arctan2(-along_y, along_z)) % 180)


def set_level(robot, at_target, run_stage, burner, current, target, increment, force_limit, hold_force):
    try:
        angle, end = degrees(current), degrees(target)
    except ValueError:
        return {"ok": False, "reason": "supply remembered current_setting and target_setting from OFF, W1–W3, 1–9"}
    if burner not in ("front_left", "front_right"):
        return {"ok": False, "reason": "select front_left or front_right"}
    state = robot.proprio()
    if angle != end and state["gripper_closed_cmd"] and state["gripper_width_m"] > K.EMPTY_W:
        return {"ok": False, "reason": "empty hand required before a setting change"}
    front = None
    while abs(end - angle) > .01:
        delta = end - angle
        result = turn_leg(robot, at_target, run_stage, burner, front, angle, delta, increment, force_limit, hold_force)
        if not result["ok"]:
            return {**result, "burner": burner, "last_completed_deg": angle, "requested_delta_deg": delta,
                    "last_completed_setting": LEVELS[round(angle / DEGREES_PER_LEVEL)]}
        front = result["front"]
        angle += result["completed_delta_deg"]
    return {"ok": True, "burner": burner, "commanded_setting": str(target).upper(), "commanded_deg": end,
            "basis": "remembered initial setting and relative hand rotation"}


def turn_leg(robot, at_target, run_stage, burner, front, angle, delta, increment, force_limit, hold_force):
    state = K.open_hand(robot)
    if state["gripper_width_m"] < .073:
        return {"ok": False, "reason": "open hand required"}
    camera = "pole"
    if "flange_pose_odom" in state and "base_pose_odom" in state:
        flange = np.linalg.inv(K.planar(*state["base_pose_odom"])) @ state["flange_pose_odom"]
        if flange[0, 3] > .45 and flange[0, 2] > .95:
            camera = "wrist"
    located = landmarks(robot, burner, camera, front)
    if located is None:
        return {"ok": False, "reason": "knob location unconfirmed"}
    obs, front = located
    base = np.array(obs["proprio"]["base_pose_odom"])
    if camera == "wrist":
        obs = K.look(robot, ("pole",), tag="knob_from_wrist")
    roll = grasp_roll(obs, front)
    # An oblique or reflective knob face can fit a diagonal through the round base.
    # Use depth for fine alignment within the remembered detent.
    roll_error = None if roll is None else (roll - angle + 90.) % 180. - 90.
    grip_angle = angle + roll_error if roll_error is not None and abs(roll_error) < DEGREES_PER_LEVEL / 2 else angle
    robot.log("knob approach", front.tolist(), "remembered", angle, "depth roll", roll, "grasp roll", grip_angle)
    result = at_target(robot, "pregrasp", obs, front, dial_deg=grip_angle, next_turn_deg=delta)
    if not (result["ok"] or result.get("within_wrist_alignment_range")):
        return result
    delta = result["planned_delta_deg"]
    located = landmarks(robot, burner, "wrist", front)
    if located is None:
        return {"ok": False, "reason": "wrist handle location unconfirmed"}
    obs, front = located
    centered = centered_handle(robot, at_target, burner, obs, front)
    if centered is None:
        return {"ok": False, "reason": "wrist alignment unconfirmed after centering"}
    obs, front = centered
    result = at_target(robot, "grasp_and_hold", obs, front, insertion_goal=.014)
    if not result["ok"]:
        return result
    if hold_force is None:
        hold_force = min(50., force_limit - 5.) if force_limit >= 45. else 0.
    result = press(robot, single_increment=True, increment_mm=increment, force_limit_n=force_limit,
                   hold_force_n=hold_force, fixed_press=True,
                   turn_return=True, setting_delta=delta)
    if not result["ok"]:
        return {**result, "setting_uncertain": True, "last_completed_deg": angle}
    result = run_stage(robot, stage="release_knob")
    if not result["ok"]:
        return {**result, "setting_uncertain": True, "commanded_deg": angle + delta}
    state = K.drive_base(robot, *base, label="restore_knob_standoff")
    if np.linalg.norm(np.array(state["base_pose_odom"][:2]) - base[:2]) > .01:
        return {"ok": False, "reason": "base standoff not recovered", "setting_uncertain": True,
                "commanded_deg": angle + delta}
    after = grasp_roll(K.look(robot, ("pole",), tag="knob_after_adjustment"), front)
    # A symmetric handle looks unchanged after a half turn, even if the grasp slipped.
    ambiguous = abs((delta + 90.) % 180. - 90.) < 9.
    if ambiguous or roll is None or after is None or abs((after - roll - delta + 90.) % 180. - 90.) > 9.:
        decision = robot.request_review(f"Hand turned {delta:+g} degrees. Did the {burner} knob follow and stay there "
                                        "after release? Inspect the knob or display.",
                                        ["approve", "return"], cameras=("pole", "wrist"))
        if decision["action"] != "approve":
            return {"ok": False, "reason": "knob motion unconfirmed", "setting_uncertain": True,
                    "last_completed_deg": angle, "attempted_delta_deg": delta}
    return {"ok": True, "front": front, "completed_delta_deg": delta}
