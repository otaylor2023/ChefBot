"""Push the outside face of the right refrigerator door around its measured hinge."""
import numpy as np

import cookkit as K

UP = np.array([0., 0., 1.])


def point(robot, question):
    for _ in range(3):
        answer = robot.request_review(question, ["point", "return"], cameras=("pole", "wrist"))
        if answer["action"] == "return":
            return None
        depth = answer.get("depth_m")
        if depth is not None and .05 < depth < 2.5:
            xyz = np.asarray(answer["origin"]) + depth * np.asarray(answer["direction"])
            if xyz.shape == (3,) and np.isfinite(xyz).all():
                return xyz
        question = "Missing depth. " + question
    return None


def door_path(hinge, seam, contact):
    radius = (contact - hinge).copy()
    radius[2] = 0.
    closed = seam - hinge
    angle = np.arctan2(radius[0] * closed[1] - radius[1] * closed[0], radius[:2] @ closed[:2])
    if not (.22 < np.linalg.norm(radius) < .65 and .25 < np.linalg.norm(closed[:2]) < .8
            and np.deg2rad(3) < abs(angle) < np.deg2rad(145)):
        return []
    axis = hinge.copy()
    axis[2] = contact[2]
    steps = int(np.ceil(np.linalg.norm(radius) * abs(angle) / .015))
    poses = []
    for theta in np.linspace(0., angle, steps + 1):
        arm = K.turn(UP, theta) @ radius
        push = np.sign(angle) * K.unit(np.cross(UP, arm))
        R = K.hand_frame(push, UP)
        poses.append(K.pose(R, axis + arm - K.TIPS * push))
    return poses


def run(robot):
    cameras = ("pole", "wrist")
    choice = robot.request_review("Confirm empty hand, clear sweep, and base parked outside the right door arc. "
                                  "Approve if open, or select return if closed or unready.",
                                  ["approve", "return"], cameras=cameras)
    if choice["action"] != "approve":
        return {"ok": False, "reason": "no closure attempted"}
    points = []
    for label in ("Select the upper right door hinge axis.",
                  "Select the center seam on the stationary left door front, where the right door will meet it.",
                  "Select a flat spot on the exterior of the open right door near its free edge, clear of the handle."):
        xyz = point(robot, label)
        if xyz is None:
            return {"ok": False, "reason": "missing door landmark"}
        points.append(xyz)
    path = door_path(*points)
    if not path:
        return {"ok": False, "reason": "door angle or landmark spacing inconclusive"}
    first = path[0]
    flip = first[:3, :3].T @ K.near_turn(robot, first[:3, :3])
    for pose in path:
        pose[:3, :3] = pose[:3, :3] @ flip
    if K.open_hand(robot)["gripper_width_m"] < .065:
        return {"ok": False, "reason": "empty hand did not open"}
    outside = first.copy()
    outside[:3, 3] -= .065 * first[:3, 2]
    if not K.move(robot, outside, 0, label="outside_right_door")["reached"]:
        return {"ok": False, "reason": "outside approach out of reach"}
    baseline = K.baseline_force(robot)
    if baseline is None:
        return {"ok": False, "reason": "missing force estimate"}
    for i, target in enumerate(path):
        state = K.move(robot, target, 0, tol_m=.006, label="door_sweep")
        _, force = K.force(robot)
        if force is None or np.linalg.norm(force - baseline) > 18 or not state["reached"]:
            robot.request_review("Door push paused. Inspect the hand and door before repositioning.",
                                 ["return"], cameras=cameras)
            return {"ok": False, "reason": "door sweep interrupted", "waypoint": i}
    retreat = path[-1].copy()
    retreat[:3, 3] -= .08 * retreat[:3, 2]
    if not K.move(robot, retreat, 0, label="withdraw_from_door")["reached"]:
        return {"ok": False, "reason": "withdrawal incomplete"}
    closed = robot.request_review("Is the right door flush with the left and staying shut?",
                                  ["approve", "return"], cameras=cameras)["action"] == "approve"
    return {"ok": closed, "reason": "closure verified" if closed else "closure unconfirmed"}
