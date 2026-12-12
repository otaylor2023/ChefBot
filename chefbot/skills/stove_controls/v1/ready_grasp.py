"""Acquire the outboard front-right stove handle from ready and leave it grasped."""
from pathlib import Path
import time

import cv2
import numpy as np

import cookkit as K


# Corresponding handle-face pixels in the saved crops of this stove.
REFERENCES = {"pole": [("pole", (93, 22)), ("pole_ready", (93, 25))],
              "wrist": [("wrist", (134, 108)), ("wrist_side", (185, 102)), ("wrist_oblique", (163, 149)), ("wrist_centered", (141, 151))]}
READY = np.array([0., -1.34, 0., -2.01, 0., 1.62, .785])


def match_face(rgb, camera, burner="front_right"):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    matches = []
    references = REFERENCES.get(camera, [])
    if burner == "front_left":
        references = {"wrist": [("wrist_0", (83, 76)), ("wrist_1", (83, 76))]}.get(camera, [])
    if camera == "pole":
        references = [("pole_aligned", (48, 18)), *references]
    if camera == "flipped":
        references = [(name, (100, 75)) for name in ("flipped_far", "flipped_centered", "flipped_aligned")
                      if Path(__file__).with_name(f"{burner}_{name}.png").is_file()]
    for name, point in references:
        ref = cv2.imread(str(Path(__file__).with_name(f"{burner}_{name}.png")), cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise RuntimeError(f"missing knob reference: {name}")
        for scale in (.7, .85, 1., 1.15, 1.3):
            patch = cv2.resize(ref, None, fx=scale, fy=scale)
            if any(a > b for a, b in zip(patch.shape, gray.shape)):
                continue
            scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                u, v = np.rint(np.asarray(point)*scale + [x, y]).astype(int)
                matches.append((score, int(u), int(v)))
                cv2.circle(scores, (x, y), max(12, patch.shape[0]//3), -1., -1)
    if not matches:
        return None
    score, u, v = max(matches)
    separation = 16 if camera == "pole" else 48
    other = max((s for s, x, y in matches if np.hypot(x-u, y-v) > separation), default=-1.)
    if score < .72 or score-other < .065:
        return None
    return u, v


def wrist_handle_pixel(cam, seed, axis):
    """Use the template for dial identity, then find its raised handle in depth."""
    if cam.get("depth") is None:
        return None
    gray = cv2.cvtColor(cam["rgb"], cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, 1.2, 65,
                               param1=100, param2=48, minRadius=32, maxRadius=100)
    if circles is None:
        return None
    candidates = [c for c in circles[0] if np.linalg.norm(c[:2]-seed) <= 1.4*c[2]]
    if len(candidates) != 1:
        return None
    x, y, radius = candidates[0]
    v, u = np.ogrid[:gray.shape[0], :gray.shape[1]]
    r2 = ((u-x)**2 + (v-y)**2) / radius**2
    axial = K.cloud(cam) @ axis
    valid = np.isfinite(axial) & (cam["depth"] > .08) & (cam["depth"] < .5)
    face = axial[valid & (r2 > .50**2) & (r2 < .82**2)]
    if len(face) < 40:
        return None
    # Measure normal to the fascia, so camera slant does not make one side
    # of a flat disk look like a protruding handle.
    relief = np.median(face) - axial
    raised = valid & (r2 < .40**2) & (relief > .004) & (relief < .045)
    # A full patch of consistent raised depth must surround the selected point.
    interior = cv2.erode(raised.astype(np.uint8), np.ones((7, 7), np.uint8))
    ys, xs = np.nonzero(interior)
    if not len(xs):
        return None
    nearest = np.argmin((xs-x)**2 + (ys-y)**2)
    return int(xs[nearest]), int(ys[nearest])


def locate(robot, camera, expected, reference=None, tolerance=.055, burner="front_right"):
    for attempt in range(2):
        obs = K.look(robot, (camera,), tag=f"locate_{camera}_{attempt}")
        cam = obs["cameras"][camera]
        pixel = match_face(cam["rgb"], reference or camera, burner)
        if pixel is not None and camera == "wrist":
            axis = np.asarray(obs["proprio"]["flange_pose_odom"])[:3, 2]
            pixel = wrist_handle_pixel(cam, pixel, axis)
        if pixel is None:
            continue
        u, v = pixel
        height, width = cam["rgb"].shape[:2]
        if not (3 <= u < width-3 and 3 <= v < height-3):
            continue
        patch = np.s_[v-3:v+4, u-3:u+4]
        depth = cam["depth"]
        if depth is None:
            continue
        d = depth[patch]
        valid = (d > .08) & (d < (1.5 if camera == "pole" else .5))
        if valid.sum() < 25 or np.percentile(d[valid], 75)-np.percentile(d[valid], 25) > .015:
            continue
        point = np.median(K.cloud(cam)[patch][valid], axis=0)
        if not np.isfinite(point).all():
            continue
        if expected is not None and np.linalg.norm(point-expected) > tolerance:
            continue
        robot.log("located handle", burner, camera, pixel, point.tolist())
        return obs, point
    return None


def run(robot, at_target, flipped=False):
    phase = "ready"
    front = None
    grasp_attempts = 0
    aligned = False
    wrist_front = None
    while True:
        state = robot.proprio()
        if phase == "ready":
            if not np.isfinite(state["arm_q"]).all() or np.max(np.abs(np.asarray(state["arm_q"])-READY)) > .12:
                reason = "Arm must start in ready at the front-right knob station."
            elif state["gripper_closed_cmd"] and .005 < state["gripper_width_m"] < .035:
                reason = "Hand appears occupied. Clear the hand before starting."
            else:
                if state["gripper_width_m"] < .073:
                    robot.gripper_move(K.OPEN_W)
                    for _ in range(35):
                        time.sleep(.15)
                        if robot.proprio()["gripper_width_m"] >= .073:
                            break
                if robot.proprio()["gripper_width_m"] >= .073:
                    phase = "pregrasp"
                    continue
                reason = "Opening the hand could not be confirmed."
        elif phase == "pregrasp":
            located = locate(robot, "pole", None)
            if located is None:
                reason = "Cannot locate the outermost front-right handle with reliable depth in the pole view."
            else:
                obs, front = located
                result = at_target(robot, "flipped_pregrasp" if flipped else "pregrasp", obs, front)
                if result["ok"] or result.get("within_wrist_alignment_range"):
                    phase = "grasp"
                    continue
                reason = result.get("reason", "Open-hand pregrasp position was not reached.")
        else:
            located = (locate(robot, "wrist", wrist_front if aligned else front, "flipped", .012 if aligned else .055) if flipped else locate(robot, "wrist", front))
            if located is None:
                reason = "Wrist view could not confirm the same handle as the pole view."
            elif robot.proprio()["gripper_width_m"] < .073:
                reason = "Open fingers required before approaching the handle."
            else:
                obs, point = located
                if flipped and not aligned:
                    result = at_target(robot, "align_grip", obs, point)
                    if result["ok"]:
                        wrist_front = point
                        aligned = True
                        continue
                elif flipped:
                    result = at_target(robot, "grasp_and_hold", obs, point, insertion_goal=.014)
                else:
                    result = at_target(robot, "grasp_and_hold", obs, point)
                if result["ok"]:
                    return result
                if (result.get("reason") == "target outside grasp approach" and not aligned
                        and 0 < result["travel"] < .015 and np.linalg.norm(result["lateral"]) < .045):
                    aligned = True
                    result = at_target(robot, "align_grip", obs, point)
                    if result["ok"]:
                        continue
                reason = result.get("reason", "Grasp unconfirmed.")
                grasp_attempts += 1
                if (grasp_attempts == 1 and result.get("retry_empty")
                        and robot.proprio()["gripper_width_m"] >= .073):
                    continue
        reply = robot.request_review(f"Front-right knob, {phase}: {reason} Inspect both views. "
                                     "Retry repeats this stage with fresh measurements; return ends the attempt.",
                                     ["retry", "return"], cameras=("pole", "wrist"))
        if reply["action"] != "retry":
            return {"ok": False, "stage": phase, "reason": reason}
        grasp_attempts = 0
