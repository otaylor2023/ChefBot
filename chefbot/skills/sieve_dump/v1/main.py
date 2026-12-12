"""Lift the pasta sieve out of the pot, let it drip, and dump it into the pan.

Find the receiving pan and the basket across the cooktop. Fit a horizontal line to the
wooden grip in RGB-D and check that its axis points back to the basket. The locate stage
reports both targets. The lift stage drains over the pot. The pour uses a checked reversible joint path.
The base: the agent parks it facing the cooktop (stove_front); the skill only slides it sideways.
"""

import json

import numpy as np

import cookkit as K
import pour_path as P

# In the base frame: half the 22-inch chassis length, a 12 cm basket envelope, and 3 cm spare.
MIN_BASKET_FORWARD_M = 0.28 + 0.12 + 0.03


def stove_side(base, *points):
    forward = np.array([np.cos(base[2]), np.sin(base[2])])
    return all(np.dot(np.asarray(point)[:2] - base[:2], forward) >= MIN_BASKET_FORWARD_M for point in points)


def grip_regions(rgb):
    """Connected warm wood-colored patches. Pasta is also warm, so color alone is insufficient."""
    from scipy import ndimage

    r, g, b = np.asarray(rgb, dtype=float).transpose(2, 0, 1)
    # Use the bright neutral cooktop surroundings to compensate for the camera's startup color cast.
    white = np.maximum(np.percentile(rgb[::8, ::8], 90, axis=(0, 1)), 1)
    r = r * np.clip(white[1] / white[0], 0.8, 1.35)
    b = b * np.clip(white[1] / white[2], 0.8, 1.35)
    warm = (r > 70) & (r > g * 1.12) & (g > b * 1.13) & (r - b > 35)
    blue = (b > 55) & (b > 1.45 * r) & (b > 1.12 * g)
    labels, _ = ndimage.label(ndimage.binary_closing(warm | blue, iterations=2))
    for i, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        mask = labels[region] == i
        if 24 <= mask.sum() <= 0.05 * warm.size:
            yield region, mask


def locate_grip(cam, basket, grip_frac):
    """Fit the long axis on the wooden insert itself, in the camera that saw the basket."""
    xyz = K.cloud(cam)
    center = np.asarray(basket["center"])
    candidates = []
    for region, mask in grip_regions(cam["rgb"]):
        points = xyz[region][mask]
        points = points[np.isfinite(points).all(axis=1) & (abs(points[:, 2] - center[2]) < 0.045)]
        if len(points) < 20:
            continue
        mid = np.median(points, axis=0)
        delta = mid[:2] - center[:2]
        radius = basket["radius"]
        distance = np.linalg.norm(delta)
        if not radius + 0.02 < distance < radius + 0.24:
            continue
        _, _, axes = np.linalg.svd(points[:, :2] - mid[:2], full_matrices=False)
        axial, across = ((points[:, :2] - mid[:2]) @ axes.T).T
        lo, hi = np.percentile(axial, [5, 95])
        width = np.ptp(np.percentile(across, [5, 95]))
        if not 0.045 < hi - lo < 0.21 or not 0.006 < width < min(0.059, (hi-lo)/1.8):
            continue
        along = axes[0]
        if along @ delta < 0:
            along, lo, hi = -along, -hi, -lo
        miss = np.linalg.norm(delta - along * (delta @ along))
        if miss > 0.035:
            continue
        gp = mid.copy()
        gp[:2] += along * (lo + grip_frac * (hi-lo))
        candidates.append((miss, gp, np.r_[along, 0.0]))
    if len(candidates) == 1:
        return candidates[0][1:]
    return None


def find_sieve(robot, observations, sieve, pot, grip_frac, expected_xy=None):
    for obs in reversed(observations):
        for camera, cam in obs["cameras"].items():
            if cam.get("depth") is None:
                continue
            vessel = K.find_container(robot, pot, obs, (camera,), near_xy=expected_xy)
            anchor = vessel["center"][:2] if vessel is not None else expected_xy
            basket = K.find_container(robot, sieve + " basket", obs, (camera,), near_xy=anchor)
            if expected_xy is not None and vessel and np.linalg.norm(vessel["center"][:2] - expected_xy) < 0.10:
                basket = vessel
            if basket and vessel and np.linalg.norm(np.subtract(basket["center"][:2], vessel["center"][:2])) < 0.09:
                basket = vessel
            if basket is None or not 0.055 < basket["radius"] < 0.17:
                continue
            grip = locate_grip(cam, basket, grip_frac)
            if grip is not None:
                xy = np.asarray(basket["center"])[:2]
                pot_top = None
                if vessel is not None and np.linalg.norm(xy - vessel["center"][:2]) < 0.09:
                    pot_top = float(vessel["top"])
                return grip, xy, pot_top
    return None


def scan_stove(robot):
    observations = []
    for i, yaw in enumerate((45, -45)):
        pose = K.view_pose(robot, yaw_deg=yaw, forward_m=.10, height_m=.80)
        K.move(robot, pose, 0, label="scan")
        observations.append(K.look(robot, ("wrist", "pole"), tag=f"scan{i}"))
    return observations


# Dimensions for the current wooden insert. The camera observes its top face.
HANDLE_THICKNESS_M = 0.016
PAD_CLEARANCE_M = 0.008
CAGE_INSET_M = HANDLE_THICKNESS_M + K.PAD_HALF + PAD_CLEARANCE_M
HANDLE_AXIS_FROM_FLANGE_M = K.PADS - CAGE_INSET_M + HANDLE_THICKNESS_M / 2


def basket_height(robot, xy, sieve):
    obs = K.look(robot, ("pole", "wrist"), tag="check_basket")
    for cam in obs["cameras"].values():
        if cam.get("depth") is None:
            continue
        heights = rim_depths(cam, xy)
        if heights is not None:
            robot.log("basket heights", heights.tolist())
            return heights
    return None


def rim_depths(cam, xy):
    xyz = K.cloud(cam)
    delta = xyz[:, :, :2] - xy
    radius = np.linalg.norm(delta, axis=2)
    ring = (cam["depth"] > 0.05) & (radius > 0.050) & (radius < 0.112)
    toward = K.unit(np.asarray(cam["cam_to_odom"])[:2, 3] - xy)
    lateral = delta @ np.array([-toward[1], toward[0]])
    heights = []
    for sign in (-1, 1):
        z = xyz[:, :, 2][ring & (sign * lateral > 0.03)]
        if len(z) < 30:
            return None
        heights.append(float(np.percentile(z, 92)))
    return np.array(heights)


def observed_rim(robot, obs, name, xy, radius_range):
    finds = K.find(robot, name, obs, ("pole",), near_xy=xy)
    if not finds:
        return None
    points = finds[0]["points"]
    rim = points[points[:, 2] > finds[0]["top"] - .015]
    if len(rim) < 30:
        return None
    center, radius, rms = K.fit_circle_xy(rim)
    if not radius_range[0] <= radius <= radius_range[1] or rms > .008:
        return None
    directions = np.sort(np.arctan2(rim[:, 1] - center[1], rim[:, 0] - center[0]))
    if np.diff(np.r_[directions, directions[0] + 2 * np.pi]).max() > np.pi:
        return None
    return center, radius, float(np.median(rim[:, 2]))


def pan_aligned(robot, expected_xy, rim_z):
    for attempt in range(2):
        obs = K.look(robot, ("pole",), tag=f"pan_alignment_{attempt + 1}")
        pan = observed_rim(robot, obs, "frying pan", expected_xy, (.09, .25))
        if pan is None:
            robot.log("alignment: pan rim fit unavailable", attempt + 1)
            continue
        center_error = float(np.linalg.norm(pan[0] - expected_xy))
        if abs(pan[2] - rim_z) >= .03 or center_error >= .04:
            robot.log("alignment: pan differs from planned location", center_error, float(pan[2] - rim_z))
            continue
        basket = observed_rim(robot, obs, "mesh sieve basket", expected_xy, (.055, .17))
        if basket is None:
            robot.log("alignment: basket rim fit unavailable", attempt + 1)
            continue
        height = float(basket[2] - pan[2])
        inset = float(pan[1] - np.linalg.norm(basket[0] - pan[0]) - basket[1])
        robot.log("alignment: basket height and inset (m)", height, inset)
        return height > .05 and inset > .015
    return True if visible_outcome(robot, "Is the sieve basket positioned directly over the receiving frying pan?") else None


def visible_outcome(robot, question, cameras=("pole",)):
    views = K.look(robot, cameras, tag="verify_outcome")["cameras"]
    images = [views[name]["rgb"] for name in cameras if name in views]
    if not images:
        return False
    response = robot.llm(K.GEMINI, question + " Answer false if obscured or uncertain.",
                         images, temperature=0, max_output_tokens=512, thinking_budget=0,
                         response_schema={"type": "object", "properties": {"confirmed": {"type": "boolean"}},
                                          "required": ["confirmed"]})
    try:
        confirmed = json.loads(response["text"]).get("confirmed") is True
        robot.log("visual check", confirmed)
        return confirmed
    except (ValueError, TypeError, AttributeError):
        robot.log("visual check returned unreadable response")
        return False


def visual_confirmation(robot, question, *, may_return=False):
    """Retry once, then keep the current posture pending an explicit decision."""
    actions = ["approve", "retry"] + (["return"] if may_return else [])
    while True:
        if any(visible_outcome(robot, question) for _ in range(2)):
            return True
        before = robot.proprio()
        review = robot.request_review(question, actions)
        after = robot.proprio()
        if (not after["gripper_closed_cmd"] or after["gripper_width_m"] > .06
                or np.max(np.abs(np.subtract(after["arm_q"], before["arm_q"]))) > WAYPOINT_TOLERANCE_RAD
                or np.max(np.abs(np.subtract(after["base_pose_odom"], before["base_pose_odom"]))) > .01):
            raise RuntimeError("posture or grip changed while waiting for visual confirmation")
        if review["action"] != "retry":
            return review["action"] == "approve"


LIFT_HEIGHT_TOLERANCE_M = .01


def drive_to(robot, goal, label):
    state = K.drive_base(robot, *goal, speed_mps=.2, label=label)
    remaining = np.linalg.norm(np.asarray(state["base_pose_odom"])[:2] - goal[:2])
    for _ in range(3):
        if remaining <= .01:
            break
        state = K.drive_base(robot, *goal, speed_mps=.2, label=label + "_settle")
        error = np.linalg.norm(np.asarray(state["base_pose_odom"])[:2] - goal[:2])
        if remaining - error < .003:
            break
        remaining = error
    return state


def normal_arm_path(start, target):
    distance = np.linalg.norm(target[:3, 3] - start[:3, 3])
    angle = K.Rotation.from_matrix(start[:3, :3].T @ target[:3, :3]).magnitude()
    seconds = max(distance / .1, angle / .625)
    return K.lerp_poses(start, target, int(np.ceil(seconds * K.HZ)) + 1)


def lift_clear(robot, seated_z, lift_m):
    """Lift to the requested height above the measured seated position."""
    start = K.flange(robot)
    remaining = seated_z + lift_m - start[2, 3]
    if remaining > lift_m + .01:
        return False, "current hand below recorded pickup height"
    if remaining > .003:
        target = start.copy()
        target[2, 3] += remaining
        state = K.follow(robot, normal_arm_path(start, target), 1)
        if not state["reached"] or state["gripper_width_m"] > .06:
            return False, "vertical lift stalled or grip opened over pot"
    if not K.flange(robot)[2, 3] >= seated_z + lift_m - LIFT_HEIGHT_TOLERANCE_M:
        return False, "requested lift height not reached"
    return True, "clear"


def grasp_handle(robot, force_n):
    robot.gripper_grasp(force_n, 0.05)
    for _ in range(8):
        state = K.hold(robot, 0.5, 1)
        status = state.get("gripper_status") or {}
        result = status.get("result")
        width = state["gripper_width_m"]
        robot.log("handle grasp width", width, "status", status)
        if not state["gripper_closed_cmd"] or status.get("busy"):
            continue
        if result == "held" and 0 < width <= 0.06:
            return True, "held"
        # Accept a completed near-closed grasp even when the driver labels it empty.
        if result == "empty" and 0 <= width <= .005:
            return True, "fully closed"
        if result in ("empty", "refused", "error"):
            return False, "handle grasp reported " + result
    return False, "handle grasp unconfirmed after four seconds"


def release_seated(robot):
    K.open_hand(robot)
    for _ in range(6):
        if robot.proprio()["gripper_width_m"] >= 0.07:
            break
        K.hold(robot, 0.5, 0)
    if robot.proprio()["gripper_width_m"] < 0.07:
        return {"ok": False, "reason": "fingers did not open"}
    p = K.lift(robot, 0.09, 0, label="clear_handle")
    K.look(robot, ("pole",), tag="released")
    return {"ok": bool(p["reached"]), "gripper_width_m": p["gripper_width_m"]}


def scan_evidence(point, observations):
    views = []
    for index, obs in enumerate(observations):
        for name, cam in obs["cameras"].items():
            if cam.get("depth") is None:
                continue
            T = np.asarray(cam["cam_to_odom"])
            q = (np.asarray(point) - T[:3, 3]) @ T[:3, :3]
            if q[2] < .05:
                continue
            uv = np.asarray(cam["K"]) @ q
            x, y = np.rint(uv[:2] / uv[2]).astype(int)
            h, w = cam["depth"].shape
            if 0 <= x < w and 0 <= y < h:
                views.append({"scan": index, "camera": name, "pixel": [int(x), int(y)],
                              "projected_depth_m": round(float(q[2]), 3),
                              "pixel_depth_m": round(float(cam["depth"][y, x]), 3)})
    return views


def project_pixels(points, cam):
    T = np.asarray(cam["cam_to_odom"])
    q = (points - T[:3, 3]) @ T[:3, :3]
    uv = q @ np.asarray(cam["K"]).T
    x, y = np.rint(uv[:, :2] / np.maximum(q[:, 2:], .001)).astype(int).T
    return x, y, q[:, 2]


def visible_free(points, cam):
    """A different exposure measured a continuous patch well behind these points."""
    from scipy.ndimage import minimum_filter

    x, y, z = project_pixels(points, cam)
    d = cam["depth"]
    h, w = d.shape
    inside = (z > .08) & (x >= 4) & (x < w-4) & (y >= 4) & (y < h-4)
    # Depth holes, invalid ranges and foreground edges all withhold clearance.
    nearest = minimum_filter(np.where((d > .08) & (d < 2.), d, 0.), size=9)
    result = np.zeros(len(points), bool)
    result[inside] = nearest[y[inside], x[inside]] > z[inside] + .08
    return result


def isolated_depth(depth):
    # A contiguous edge or a thin cable may have supporting pixels on just one side.
    h, w = depth.shape
    padded = np.pad(depth, 1, constant_values=0)
    supported = np.zeros_like(depth, bool)
    for y in range(3):
        for x in range(3):
            if (x, y) != (1, 1):
                neighbor = padded[y:y+h, x:x+w]
                supported |= (neighbor > .08) & (np.abs(depth - neighbor) <= .02)
    return ~supported


def contradicted_returns(points, source, observations):
    """Confirm a singleton vanished on a repeat exposure, or from two distinct viewpoints."""
    source_pose = np.asarray(source["cam_to_odom"])
    witnesses = []
    contradicted = np.zeros(len(points), bool)
    for obs in observations:
        for name, cam in obs["cameras"].items():
            if name != "pole" or cam is source or cam.get("depth") is None:
                continue
            pose = np.asarray(cam["cam_to_odom"])
            xyz = pose[:3, 3]
            baseline = np.linalg.norm(xyz - source_pose[:3, 3])
            if (baseline < .005 and np.linalg.norm(pose[:3, :3] - source_pose[:3, :3]) < .01
                    and cam["depth"].shape == source["depth"].shape and np.allclose(cam["K"], source["K"])):
                contradicted |= visible_free(points, cam)
            elif baseline >= .12:
                free = visible_free(points, cam)
                for other_xyz, other_free in witnesses:
                    if np.linalg.norm(other_xyz - xyz) >= .12:
                        contradicted |= free & other_free
                witnesses.append((xyz, free))
    return contradicted


def attachment_frames(state):
    # Bounding spheres select candidates for the motion test. Proximity alone
    # cannot distinguish a wire on the arm from a wire hanging from the stove.
    frames = [(np.asarray(state["flange_pose_odom"]), np.array([0., 0., .07]), .15)]
    if "arm_q" in state and "base_pose_odom" in state:
        base = K.planar(*state["base_pose_odom"])
        joints = P.fr3.frames(state["arm_q"])
        for link, (center, radius, _) in P.link_bounds.BOUNDS.items():
            frames.append((base @ joints[link - 1], center, radius + .04))
    return frames


POLE_CLEARANCE_MIN_DEPTH_M = .30
CLEARANCE_MAX_DEPTH_M = 2.


def moving_arm_returns(points, obs, observations, camera):
    """Match a return at its predicted arm-relative position after it vacates its old position."""
    from scipy.spatial import cKDTree

    flex_trees = {}
    moving = np.zeros(len(points), bool)
    for index, (frame, center, radius) in enumerate(attachment_frames(obs["proprio"])):
        world_center = frame[:3, :3] @ center + frame[:3, 3]
        ids = np.flatnonzero(~moving & (np.linalg.norm(points - world_center, axis=1) <= radius))
        if not len(ids):
            continue
        local = (points[ids] - frame[:3, 3]) @ frame[:3, :3]
        for other in observations:
            cam = other["cameras"].get(camera)
            if other is obs or cam is None or cam.get("depth") is None:
                continue
            frames = attachment_frames(other["proprio"])
            if index >= len(frames):
                continue
            pose = frames[index][0]
            predicted = local @ pose[:3, :3].T + pose[:3, 3]
            shifted = np.linalg.norm(predicted - points[ids], axis=1) > .05
            x, y, z = project_pixels(predicted, cam)
            depth = cam["depth"]
            h, w = depth.shape
            seen = np.flatnonzero(shifted & (z > .08) & (z < 2.) &
                                  (x >= 0) & (x < w) & (y >= 0) & (y < h))
            if not len(seen):
                continue
            # The old location must be visibly empty for rigid and flexing parts alike.
            seen = seen[visible_free(points[ids[seen]], cam)]
            rigid = np.abs(depth[y[seen], x[seen]] - z[seen]) <= .008
            moving[ids[seen[rigid]]] = True
            loose = seen[~rigid]
            if camera != "pole" or not len(loose):
                continue
            # A cable can bend relative to its mounting link. Allow 25 mm of flex,
            # requiring that the matched location was also empty before the move.
            if id(cam) not in flex_trees:
                valid = (depth > .08) & (depth < CLEARANCE_MAX_DEPTH_M)
                flex_trees[id(cam)] = cKDTree(K.cloud(cam)[valid])
            tree = flex_trees[id(cam)]
            distances, nearest = tree.query(predicted[loose], distance_upper_bound=.025)
            found = np.isfinite(distances)
            if np.any(found):
                hits = ids[loose[found]]
                moving[hits] |= visible_free(tree.data[nearest[found]], obs["cameras"][camera])
    return moving


def cooktop_scan(observations, base_pose, pot_xy, pan_xy, parked, extra_views=(), *,
                 pole_min_depth_m=POLE_CLEARANCE_MIN_DEPTH_M):
    from scipy.spatial import cKDTree

    points = []
    coverage = np.zeros(2, dtype=int)
    base = K.planar(*base_pose)
    witnesses = [*observations, *extra_views, parked]
    for obs in observations:
        cam = obs["cameras"].get("pole")
        if cam is None or cam.get("depth") is None:
            continue
        cloud = K.cloud(cam)
        valid = (cam["depth"] >= pole_min_depth_m) & (cam["depth"] < CLEARANCE_MAX_DEPTH_M)
        suspect = valid & isolated_depth(cam["depth"])
        if np.any(suspect):
            repeat = [obs["repeat_view"]] if "repeat_view" in obs else []
            valid[suspect] = ~contradicted_returns(cloud[suspect], cam, witnesses + repeat)
        xyz = cloud[valid]
        root = (xyz - base[:3, 3]) @ base[:3, :3]
        xyz = xyz[(root[:, 0] > .13) & (root[:, 0] < 1.1) &
                  (np.abs(root[:, 1]) < 1.0) & (root[:, 2] > .05)]
        scene_points = xyz[~moving_arm_returns(xyz, obs, witnesses, "pole")]
        points.append(scene_points)
        # The pole is fixed. Use each vessel’s clearest view without double counting.
        for index, xy in enumerate((pot_xy, pan_xy)):
            count = np.count_nonzero(np.linalg.norm(scene_points[:, :2] - xy, axis=1) < .13)
            coverage[index] = max(coverage[index], count)
    if np.any(coverage < 100):
        return None
    return cKDTree(np.concatenate(points))


def run(robot, stage="all", pot="pot", pan="frying pan", sieve="mesh sieve", drip_s=2.0, dump_deg=120.0,
        lift_m=0.16, clear_m=0.08, basket_from_grasp_m=-1.0, force_n=70.0, grip_frac=0.5,
        pan_forward_m=-1.0, pan_left_m=0.0, pan_top_m=-1.0, set_back_z=-1.0, pot_top_m=-1.0, handle_yaw_deg=None, operator_confirmed_empty=False,
        pole_min_depth_m=POLE_CLEARANCE_MIN_DEPTH_M):
    stage = str(stage).lower()
    empty_trial = stage == "empty_trial"
    pasta_trial = stage == "pasta_trial"
    transfer_trial = empty_trial or pasta_trial
    if stage in ("all", "dump"):
        return {"ok": False, "reason": "automatic transfer awaits verified whole-arm clearance at the stove"}
    if transfer_trial:
        if not .08 < pole_min_depth_m < CLEARANCE_MAX_DEPTH_M:
            return {"ok": False, "reason": "pole clearance minimum depth must be between 0.08 and 2 metres (exclusive)"}
        stage = "all"
    if stage == "finish_lift":
        if not (0 < set_back_z and 0 < pot_top_m and 0 < basket_from_grasp_m and handle_yaw_deg is not None
                and 0 < lift_m <= .16):
            return {"ok": False, "reason": "need the measured pickup geometry and a bounded lift"}
        state = robot.proprio()
        if not state["gripper_closed_cmd"] or state["gripper_width_m"] > .06:
            return {"ok": False, "reason": "handle cage is open"}
        F = K.flange(robot)
        if not set_back_z - .005 <= F[2, 3] <= set_back_z + .19:
            return {"ok": False, "reason": "hand outside the recorded lift range"}
        if not visible_outcome(robot, "Is the mesh sieve held by its handle directly above or seated inside the pasta pot?"):
            return {"ok": False, "reason": "sieve over source pot unconfirmed"}
        ok, reason = lift_clear(robot, set_back_z, lift_m)
        return {"ok": ok, "reason": reason, "hand_rise_m": float(K.flange(robot)[2, 3] - set_back_z)}
    if stage == "dump" and not (0 < set_back_z and 0 < basket_from_grasp_m and 0 < pot_top_m):
        return {"ok": False, "reason": "dump requires the measured seated height, pot rim and basket offset from lift"}
    if stage in ("all", "lift", "dump") and not 0 < float(lift_m) <= 0.16:
        return {"ok": False, "reason": "lift travel must be positive and at most 0.16 m"}
    if stage == "release_seated":
        return release_seated(robot)
    if stage == "lower_to_pot":
        start = K.flange(robot)
        distance = start[2, 3] - float(set_back_z)
        if not 0 < distance <= 0.30:
            return {"ok": False, "reason": "need the recorded seated flange height directly below"}
        target = start.copy()
        target[2, 3] = float(set_back_z)
        p = K.follow(robot, normal_arm_path(start, target), 1)
        K.look(robot, ("pole",), tag="seated")
        return {"ok": bool(p["reached"]), "reason": "lowering finished, grip retained"}
    if stage == "lift_more":
        if robot.proprio()["gripper_width_m"] > 0.045:
            return {"ok": False, "reason": "hand is open"}
        start = K.flange(robot)
        target = start.copy()
        target[2, 3] += 0.04
        p = K.follow(robot, normal_arm_path(start, target), 1)
        K.look(robot, ("pole",), tag="after_increment")
        return {"ok": bool(p["reached"]), "hand_rise_m": float(K.flange(robot)[2, 3] - start[2, 3])}

    if stage not in ("all", "lift", "dump", "locate"):
        return {"ok": False, "reason": "stage must be all, lift or dump"}
    tucked_view = K.look(robot, ("pole",), tag="tucked_map") if pasta_trial else None
    observations = ([K.look(robot, ("wrist", "pole"), tag="held_view")] if stage == "dump"
                    else scan_stove(robot))
    scene = None
    pan_rim = None
    if stage == "dump" and float(pan_forward_m) > 0 and float(pan_top_m) > 0:
        B = K.planar(*robot.proprio()["base_pose_odom"])
        c = B @ np.r_[float(pan_forward_m), float(pan_left_m), 0.0, 1.0]
        pan_rim = {"center": c[:3], "top": float(pan_top_m)}
    else:
        # Ask only about the pan on each image. A separate wrist view may contain only the sieve.
        queries = {"pan": f"centre inside the {pan} on the other burner from the sieve",
                   "pan_rim": f"nearest lip of that same {pan}"}
        for obs in observations:
            for cam in obs["cameras"].values():
                if cam.get("depth") is None:
                    continue
                pts = K.gemini_points(robot, cam, queries)
                c, rim = pts["pan"], pts["pan_rim"]
                if c is not None and rim is None:
                    fit = K.find_container(robot, pan, obs, near_xy=c[:2])
                    if fit and np.linalg.norm(np.subtract(fit["center"][:2], c[:2])) < 0.05:
                        pan_rim = fit
                        break
                if c is not None and rim is not None and 0.055 < np.linalg.norm(c[:2]-rim[:2]) < 0.25:
                    pan_rim = {"center": c, "top": max(c[2], rim[2])}
                    break
            if pan_rim is not None:
                break
    if stage != "lift" and pan_rim is None:
        return {"ok": False, "reason": "could not locate the receiving pan and its rim"}

    if stage in ("all", "lift", "locate"):
        found = find_sieve(robot, observations, sieve, pot, float(grip_frac))
        if found is None:
            return {"ok": False, "reason": "could not resolve a wooden grip pointing out from the sieve basket"}
        h, sieve_xy, initial_pot_top = found
        if pan_rim and np.linalg.norm(sieve_xy - pan_rim["center"][:2]) < 0.16:
            return {"ok": False, "reason": "pan and sieve localizations overlap"}
        if stage == "locate":
            return {"ok": True, "grasp_odom": h[0].tolist(), "axis": h[1].tolist(),
                    "basket_xy": sieve_xy.tolist(), "pan": list(pan_rim["center"])}
        before = np.asarray(robot.proprio()["base_pose_odom"])
        left = np.array([-np.sin(before[2]), np.cos(before[2])])
        lateral = np.dot(h[0][:2] - before[:2], left)
        park_xy = before[:2] + np.clip(lateral, -.7, .7) * left
        if transfer_trial:
            # Leave room for the basket on the stove side before picking it up.
            forward = np.array([np.cos(before[2]), np.sin(before[2])])
            distance = min(np.dot(xy - park_xy, forward) for xy in (sieve_xy, np.asarray(pan_rim["center"])[:2]))
            backoff = max(0., MIN_BASKET_FORWARD_M + .015 - distance)
            if backoff > .10:
                return {"ok": False, "reason": "cookware outside pickup parking range"}
            park_xy -= backoff * forward
            robot.log("pickup parking backoff_m", round(float(backoff), 4))
        parked_state = drive_to(robot, np.r_[park_xy, before[2]], "to_handle")
        travel = np.linalg.norm(np.asarray(parked_state["base_pose_odom"])[:2] - before[:2])
        if abs(lateral) > 0.08 and travel < 0.01:
            return {"ok": False, "reason": "base did not move toward handle; check drivetrain"}
        # Base motion has measurable odometry error. Reobserve from the parked base before descending.
        view = K.view_pose(robot, target_xy=(h[0][:2] + sieve_xy) / 2, pitch_deg=50)
        K.move(robot, view, 0, label="look_at_grip")
        parked = K.look(robot, ("wrist", "pole"), tag="parked")
        near = find_sieve(robot, [parked], sieve, pot, float(grip_frac), expected_xy=sieve_xy)
        if near is None or np.linalg.norm(near[1] - sieve_xy) > 0.15:
            return {"ok": False, "reason": "could not confirm the sieve after parking"}
        h, sieve_xy, parked_pot_top = near
        pot_tops = [z for z in (initial_pot_top, parked_pot_top) if z is not None and np.isfinite(z)]
        if not pot_tops:
            return {"ok": False, "reason": "pot rim height unavailable before grasp"}
        if transfer_trial:
            scene = cooktop_scan([tucked_view] if pasta_trial else observations, before, sieve_xy,
                                 np.asarray(pan_rim["center"])[:2], parked, observations if pasta_trial else (),
                                 pole_min_depth_m=pole_min_depth_m)
            if scene is None:
                return {"ok": False, "reason": "insufficient depth coverage of pot or pan"}
            if pasta_trial:
                robot.save_checkpoint("pan_scene", points_odom=scene.data)
        pot_top = max(pot_tops)
        gp, flat = h
        gp[2] -= CAGE_INSET_M
        robot.log("pad center below handle top", CAGE_INSET_M)
        robot.log("grasp the handle at", np.round(gp, 3).tolist(), "axis", np.round(flat, 3).tolist())
        R = K.near_turn(robot, K.down_frame(np.cross([0.0, 0.0, 1.0], flat)))  # straight down, the fingers across the handle
        pre = K.flange_for(R, gp + [0, 0, 0.08])
        K.open_hand(robot)
        p = K.move(robot, pre, 0, label="pregrasp")
        if not p["reached"]:
            return {"ok": False, "reason": "could not get over the sieve's handle: out of reach from here"}
        if not K.follow(robot, normal_arm_path(K.flange(robot), K.flange_for(R, gp)), 0)["reached"]:
            return {"ok": False, "reason": "grasp point was not reached"}
        K.look(robot, ("wrist", "pole"), tag="at_grip")
        held, reason = grasp_handle(robot, force_n)
        if not held:
            return {"ok": False, "reason": reason}
        F_in = K.flange(robot)
        basket = float(np.linalg.norm(sieve_xy - gp[:2]))
        ok, reason = lift_clear(robot, F_in[2, 3], lift_m)
        if not ok:
            return {"ok": False, "reason": reason}
        drain_until = robot.proprio()["sim_time_s"] + max(0., float(drip_s))
        # Keep the last joint command while computing. The real controller holds
        # it on every tick, including ticks spent in the planner.
        p = K.hold(robot, min(.4, max(0., float(drip_s))) if transfer_trial else float(drip_s), 1)
        F_up = np.asarray(p["flange_pose_odom"])
        if p["gripper_width_m"] > 0.06:
            return {"ok": False, "reason": "grip opened while draining"}
        if not F_up[2, 3] >= F_in[2, 3] + lift_m - LIFT_HEIGHT_TOLERANCE_M:
            return {"ok": False, "reason": "lift height lost while draining"}
        if stage == "lift":
            res = {"ok": True, "reason": "holding the sieve over the pot, drained", "basket_from_grasp_m": round(basket, 4),
                   "set_back_z": round(float(F_in[2, 3]), 4), "pot_top_m": round(pot_top, 4)}
            res["handle_yaw_deg"] = float(np.rad2deg(np.arctan2(flat[1], flat[0]) - robot.proprio()["base_pose_odom"][2]))
            if pan_rim is not None:  # for stage dump (its own run, its own odom): the pan from the base as it is now
                B = K.planar(*robot.proprio()["base_pose_odom"])
                q = np.linalg.inv(B) @ np.r_[pan_rim["center"][:2], 0.0, 1.0]
                res.update(pan_forward_m=round(float(q[0]), 4), pan_left_m=round(float(q[1]), 4),
                           pan_top_m=round(float(pan_rim["top"]), 4))
            return res
    else:
        F_up = K.flange(robot)
        state = robot.proprio()
        if not state.get("gripper_closed_cmd") or state["gripper_width_m"] > 0.06:
            return {"ok": False, "reason": "stage dump requires a closed cage around the lifted handle"}
        if not visible_outcome(robot, "Is the loaded basket held clear directly above the pasta pot?"):
            return {"ok": False, "reason": "loaded basket over pot unconfirmed"}
        basket = float(basket_from_grasp_m)
        pot_top = float(pot_top_m)
        F_in = F_up.copy()
        F_in[2, 3] = float(set_back_z) if set_back_z > 0 else F_up[2, 3] - float(lift_m)

    # dump: slide the base left so the hand is in front of where it holds the basket over the pan; the basket's centre
    # over the pan's, then turned over about the handle (which passes through it)
    F_pot = F_up.copy()  # over the pot (odom): back here after
    base_at_pot = np.array(robot.proprio()["base_pose_odom"], float)
    R = F_up[:3, :3]
    grip = F_up[:3, 3] + HANDLE_AXIS_FROM_FLANGE_M * R[:, 2]
    if stage == "all":
        out_dir = flat
    elif handle_yaw_deg is not None:
        yaw = np.deg2rad(float(handle_yaw_deg)) + base_at_pot[2]
        out_dir = np.array([np.cos(yaw), np.sin(yaw), 0.])
    else:
        out_dir = K.unit(np.cross(K.closing_dir(R), [0.0, 0.0, 1.0]))
    pot_xy = grip[:2] - basket * out_dir[:2]  # the basket's centre, back along the handle from the grasp
    if stage == "dump":
        # Either end of the handle can face the robot. Resolve its sign from the suspended basket.
        for direction in ((out_dir,) if handle_yaw_deg is not None else (out_dir, -out_dir)):
            candidate = grip[:2] - basket * direction[:2]
            rim = basket_height(robot, candidate, sieve)
            if rim is not None and np.all((rim > grip[2] - 0.10) & (rim < grip[2] + 0.04)):
                pot_xy, out_dir = candidate, direction
                break
        else:
            return {"ok": False, "reason": "cannot verify the basket at the held handle before transfer"}
        if F_up[2, 3] < set_back_z + lift_m - .01:
            ok, reason = lift_clear(robot, set_back_z, lift_m)
            if not ok:
                return {"ok": False, "reason": reason}
            F_up = F_pot = K.flange(robot)
            grip = F_up[:3, 3] + HANDLE_AXIS_FROM_FLANGE_M * F_up[:3, 2]
            pot_xy = grip[:2] - basket * out_dir[:2]
    pan_c = np.array(pan_rim["center"])
    # A lateral base slide preserves forward clearance; the subsequent straight arm segment
    # lies between its two endpoints. Check both basket centers, including its radius and margin.
    if not stove_side(base_at_pot, pot_xy, pan_c):
        return {"ok": False, "reason": "pot-to-pan route would take the basket over the base"}
    state = robot.proprio()
    loaded_scene = scene if pasta_trial else None
    plan, reason = transfer_plan(state, pan_rim, pot_top, basket, out_dir, dump_deg, loaded_scene, robot.log)
    if transfer_trial:
        remaining = drain_until - robot.proprio()["sim_time_s"]
        after = K.hold(robot, remaining, 1) if remaining > 0 else robot.proprio()
        if after["gripper_width_m"] > .06 or after["flange_pose_odom"][2][3] < F_in[2, 3] + lift_m - LIFT_HEIGHT_TOLERANCE_M:
            return {"ok": False, "reason": "grip or lift height lost during drain"}
        # A small settling error is handled by the measured pan-side replan.
        # A larger change gets a fresh preflight before moving the base.
        if (np.max(np.abs(np.subtract(after["arm_q"], state["arm_q"]))) > WAYPOINT_TOLERANCE_RAD
                or np.linalg.norm(np.subtract(after["base_pose_odom"], state["base_pose_odom"])) > .001):
            plan, reason = transfer_plan(after, pan_rim, pot_top, basket, out_dir, dump_deg, loaded_scene, robot.log)
        state = after
    if plan is None:
        return {"ok": False, "reason": reason}
    if pasta_trial and lift_m < .16:
        if not visual_confirmation(robot, "Is the bottom of the suspended sieve completely above the pot rim, with a visible gap for the sideways carry?"):
            return {"ok": False, "reason": "shorter lift clearance unconfirmed"}
    target_base, clearance = plan
    seed = np.asarray(state["arm_q"])
    base_at_pot = np.asarray(state["base_pose_odom"])
    F_pot = np.asarray(state["flange_pose_odom"])
    R = F_pot[:3, :3]
    if not P.clear(seed, pot_top):
        return {"ok": False, "reason": "arm clearance insufficient for lateral carry"}
    if transfer_trial:
        if empty_trial and operator_confirmed_empty is True:
            robot.log("empty basket confirmed by operator for this trial")
        elif empty_trial and not visible_outcome(robot, "Is the suspended mesh basket empty of pasta? Pasta in the pot is fine.",
                                 ("pole", "wrist")):
            return {"ok": False, "reason": "empty basket unconfirmed"}
        receding = P.receding_carry_points(seed, K.planar(*base_at_pot), K.planar(*target_base), scene)
        for b in np.linspace(base_at_pot, target_base, 80):
            nearest = P.nearest_observed(seed, K.planar(*b), scene, receding, True)
            if nearest["margin_m"] <= 0:
                nearest["carry_travel_m"] = float(np.linalg.norm(b[:2] - base_at_pot[:2]))
                nearest["views"] = scan_evidence(nearest["scan_odom_m"], observations)
                if pasta_trial:
                    robot.log("loaded carry clearance", nearest)
                    return {"ok": False, "reason": "loaded carry route unverified, holding over pot"}
                robot.log("carry clearance warning", nearest)
                break
    p = drive_to(robot, target_base, "to_pan")
    if np.linalg.norm(np.asarray(p["base_pose_odom"])[:2] - target_base[:2]) > .015:
        return {"ok": False, "reason": "lateral carry stopped short, holding upright"}
    F_up = K.flange(robot)
    grip = F_up[:3, 3] + HANDLE_AXIS_FROM_FLANGE_M * R[:, 2]
    pot_xy = grip[:2] - basket * out_dir[:2]
    if not stove_side(np.array(robot.proprio()["base_pose_odom"]), pot_xy, pan_c):
        return {"ok": False, "reason": "measured base position leaves insufficient drip clearance"}
    shift = np.r_[pan_c[:2] - pot_xy, 0.0]
    F_carry = F_up.copy()
    # After the lateral carry, approach at the calculated pan clearance. Holding the maximum
    # lift height here can put an otherwise reachable pan beyond the arm's workspace.
    F_carry[2, 3] = clearance
    F_over = F_carry.copy()
    F_over[:3, 3] += shift
    return pour_and_return(robot, F_over, F_carry, F_pot, F_in, base_at_pot, out_dir, basket, dump_deg, float(pan_rim["top"]), scene, empty_trial=empty_trial)


def transfer_plan(state, pan_rim, pot_top, basket, out_dir, dump_deg, loaded_scene, log):
    F_up = np.asarray(state["flange_pose_odom"])
    seed = np.asarray(state["arm_q"])
    base_at_pot = np.asarray(state["base_pose_odom"])
    pan_c = np.asarray(pan_rim["center"])
    grip = F_up[:3, 3] + HANDLE_AXIS_FROM_FLANGE_M * F_up[:3, 2]
    pot_xy = grip[:2] - basket * out_dir[:2]
    if not stove_side(base_at_pot, pot_xy, pan_c):
        return None, "pot-to-pan route would take the basket over the base"
    pan_top = float(pan_rim["top"])
    if pan_top > pot_top:
        return None, "receiving rim higher than verified carry clearance"
    clearance = F_up[2, 3] - min(.05, max(0., pot_top - pan_top - .02))
    if not P.clear(seed, pot_top):
        return None, "arm clearance insufficient for lateral carry"
    lateral = np.array([-np.sin(base_at_pot[2]), np.cos(base_at_pot[2])])
    travel = np.dot(pan_c[:2] - pot_xy, lateral)
    if abs(travel) > .70:
        return None, "pan beyond lateral transfer range"
    reason = "no clear pour and return from predicted pan posture, holding over pot"
    offsets = (0., -.03, .03) if loaded_scene is not None else (0.,)
    for offset in offsets:
        candidate = travel + offset
        if abs(candidate) > .70:
            continue
        target_base = base_at_pot.copy()
        target_base[:2] += candidate * lateral
        predicted = F_up.copy()
        predicted[:2, 3] += candidate * lateral
        near_pan = predicted.copy()
        near_pan[2, 3] = clearance
        over_pan = near_pan.copy()
        over_pan[:2, 3] += pan_c[:2] - pot_xy - candidate * lateral
        preflight = planned_pour(seed, target_base, predicted, near_pan, over_pan, out_dir, dump_deg, pan_top, log)
        if preflight is None:
            continue
        if loaded_scene is not None:
            base = K.planar(*target_base)
            if not all(P.observed_path_clear(path, base, loaded_scene) for path in preflight[:2]):
                reason = "loaded pan path unverified, holding over pot"
                continue
        return (target_base, clearance), None
    return None, reason


def pour_pose(start, axis, angle):
    """Roll the basket over the pan while keeping the wrist at its starting height."""
    rotation = K.turn(axis, angle) @ start[:3, :3]
    handle_xy = start[:2, 3] + HANDLE_AXIS_FROM_FLANGE_M * start[:2, 2]
    wrist = start[:3, 3].copy()
    wrist[:2] = handle_xy - HANDLE_AXIS_FROM_FLANGE_M * rotation[:2, 2]
    return K.pose(rotation, wrist)


WAYPOINT_TOLERANCE_RAD = .025
POUR_TRACKING_LIMIT_RAD = .045
POUR_JOINT_STEP_RAD = .375 / K.HZ  # normal profile joint rate, rad/s to rad/tick


def joint_waypoint(robot, goal, rim_z, tolerance_rad=WAYPOINT_TOLERANCE_RAD, *, at_tip=False, advance_on_timeout=False, last_command=None):
    state = robot.proprio()
    errors = []
    for attempt in range(9):
        q = np.asarray(state["arm_q"])
        if state["gripper_width_m"] > .06 or not P.segment(q, goal, rim_z):
            return False
        error = np.abs(goal - q)
        errors.append(float(error.max()))
        if errors[-1] < tolerance_rad or (at_tip and errors[-1] <= POUR_TRACKING_LIMIT_RAD):
            return True
        if attempt == 8:
            # Eight six-tick commands at 15 Hz give the wrist 3.2 s to settle.
            if advance_on_timeout:
                robot.log("skipping short pour target", {"max_joint_error_rad": errors[-1]})
                return True
            joint = int(np.argmax(error))
            robot.log("waypoint failed to settle", {"joint": joint + 1, "target_rad": float(goal[joint]),
                      "measured_rad": float(q[joint]), "max_error_rad": errors})
            return False
        # Recheck measured tracking at small intervals; the host additionally
        # applies its joint-rate, self-collision and chassis guards on each tick.
        origin = q if last_command is None else last_command
        if last_command is not None and not P.segment(origin, goal, rim_z):
            return False
        ticks = max(1, int(np.ceil(np.max(np.abs(goal - origin)) / POUR_JOINT_STEP_RAD)))
        fractions = np.minimum(np.arange(1, 7) / ticks, 1.)
        commands = origin + fractions[:, None] * (goal - origin)
        robot.act_joints([command.tolist() + [1.] for command in commands])
        last_command = commands[-1]
        state = robot.proprio()


def stream_path(robot, path, rim_z, *, at_tip=False, from_tip=False, skip_short=True):
    """Stream a checked joint path at 15 Hz; settle only at its endpoint."""
    state = robot.proprio()
    measured = np.array(state["arm_q"])
    start_tolerance = POUR_TRACKING_LIMIT_RAD if from_tip else WAYPOINT_TOLERANCE_RAD
    if not np.all(np.abs(measured - path[0]) <= start_tolerance):
        return False
    if from_tip:
        if not P.segment(measured, path[1], rim_z):
            return False
        path = [measured, *path[1:]]
    start = path[0]
    recent_targets = [np.asarray(start)]
    previous_short_pose = None
    for index, goal in enumerate(path[1:], start=1):
        if not P.segment(start, goal, rim_z):
            return False
        count = max(1, int(np.ceil(np.max(np.abs(goal - start)) / POUR_JOINT_STEP_RAD)))
        rows = np.linspace(start, goal, count + 1)[1:]
        start = goal
        for i in range(0, len(rows), 8):
            batch = rows[i:i + 8]
            if state["gripper_width_m"] > .06 or not P.segment(measured, batch[0], rim_z):
                return False
            before = measured
            state = robot.act_joints([q.tolist() + [1.] for q in batch])["proprio"]
            measured = np.array(state["arm_q"])
            if state["gripper_width_m"] > .06 or not P.clear(measured, rim_z):
                return False
            # The wrist can follow a few ticks behind the command while moving
            # along the planned path. Compare all seven joints to the same tick.
            recent_targets = (recent_targets + list(batch))[-5:]
            error = np.max(np.abs(measured - batch[-1]))
            if error <= POUR_TRACKING_LIMIT_RAD:
                continue
            progress = np.max(np.abs(before - batch[-1])) - error
            if progress > .001 and np.any(np.max(np.abs(recent_targets - measured), axis=1) <= POUR_TRACKING_LIMIT_RAD):
                continue
            # Allow 48 control ticks for this waypoint, then start the next
            # segment from the measured joints, even if this one fell short.
            intermediate = index < len(path) - 1
            tolerance = POUR_TRACKING_LIMIT_RAD if intermediate else WAYPOINT_TOLERANCE_RAD
            if not joint_waypoint(robot, goal, rim_z, tolerance, advance_on_timeout=intermediate and skip_short,
                                  at_tip=at_tip and not intermediate, last_command=batch[-1]):
                return False
            if not intermediate:
                return True
            state = robot.proprio()
            measured = np.array(state["arm_q"])
            if np.max(np.abs(goal - measured)) >= tolerance:
                if previous_short_pose is not None and np.max(np.abs(measured - previous_short_pose)) < .003:
                    robot.log("arm stationary across two pour targets", {"target_index": index})
                    return False
                previous_short_pose = measured
                start = measured
                recent_targets = [measured]
            else:
                # The arm is already following this target. Restarting the
                # command from the lagging wrist would briefly reverse it.
                previous_short_pose = None
                start = goal
                recent_targets = [goal]
            break
        else:
            previous_short_pose = None
    return joint_waypoint(robot, path[-1], rim_z, at_tip=at_tip, last_command=path[-1])


def planned_pour(seed, base_pose, at, F_carry, F_over, out_dir, dump_deg, rim_z, log=None):
    inverse = np.linalg.inv(K.planar(*base_pose))
    measured = P.fr3.flange(seed)
    desired = inverse @ at
    if np.linalg.norm(desired - measured) > .02:
        if log:
            log("pour start mismatch", {"position_m": float(np.linalg.norm(desired[:3, 3] - measured[:3, 3])),
                "angle_rad": float(K.Rotation.from_matrix(measured[:3, :3].T @ desired[:3, :3]).magnitude())})
        return None
    approach_targets = K.lerp_poses(at, F_carry, 8) + K.lerp_poses(F_carry, F_over, 12)
    approach = P.plan(seed, [inverse @ pose for pose in approach_targets], rim_z)
    if approach is None:
        if log:
            log("pour approach infeasible", {"pan_target_root": (inverse @ F_over)[:3, 3].tolist()})
        return None
    limit = min(float(dump_deg), 120.)
    if not 0 < limit <= 120:
        return None
    angles = np.linspace(0., limit, max(2, int(np.ceil(limit / 2)) + 1))
    for sign in (1., -1.):
        poses = [inverse @ pour_pose(F_over, out_dir, np.deg2rad(sign * a)) for a in angles[1:]]
        tilt = P.plan(approach[-1], poses, rim_z)
        if tilt is not None:
            break
        if log:
            log("pour tilt infeasible", {"direction": sign, "goal_deg": limit})
    else:
        return None
    return approach, tilt, angles


def rock_at_tip(robot, tilt, angles, rim_z):
    """Back off up to six degrees along the checked pour arc and tip once more."""
    first = int(np.searchsorted(angles, angles[-1] - 6.))
    arc = tilt[first:]
    for leg in (arc[::-1], arc):
        if not stream_path(robot, leg, rim_z, from_tip=True, at_tip=True, skip_short=False):
            return False
    return True


def pour_and_return(robot, F_over, F_carry, F_pot, F_in, base_at_pot, out_dir, basket, dump_deg, rim_z, scene=None, *, empty_trial=False):
    state = robot.proprio()
    path = planned_pour(np.array(state["arm_q"]), state["base_pose_odom"], np.asarray(state["flange_pose_odom"]), F_carry,
                        F_over, out_dir, dump_deg, rim_z, robot.log)
    if path is None:
        return {"ok": False, "reason": "no clear pour and return from measured pan posture, holding upright"}
    approach, tilt, angles = path
    if scene is not None and not empty_trial:
        base = K.planar(*state["base_pose_odom"])
        if not all(P.observed_path_clear(segment, base, scene) for segment in (approach, tilt)):
            return {"ok": False, "reason": "measured loaded pan path unverified, holding upright"}
    if scene is not None and not empty_trial:
        robot.save_checkpoint("pan_plan", approach=approach, tilt=tilt, angles=angles,
                              pan_base=state["base_pose_odom"], pot_base=base_at_pot, pot_flange=F_pot,
                              seated_flange=F_in, over_flange=F_over, basket=basket, axis=out_dir, rim_z=rim_z)
    robot.log("pan plan", {"pot_base": base_at_pot.tolist(), "pot_flange": F_pot.tolist(),
              "seated_flange": F_in.tolist(), "pan_base": state["base_pose_odom"],
              "rim_z": rim_z, "approach": np.asarray(approach).tolist(), "tilt": np.asarray(tilt).tolist()})
    if not stream_path(robot, approach, rim_z, skip_short=False):
        return {"ok": False, "reason": "pan approach tracking stopped"}
    expected_xy = (F_over[:3, 3] + HANDLE_AXIS_FROM_FLANGE_M * F_over[:3, 2] - basket * out_dir)[:2]
    alignment = pan_aligned(robot, expected_xy, rim_z)
    note = ""
    measured_failure = alignment is False
    while alignment is not True:
        actions = ["retry", "reposition", "return"]
        if not measured_failure:
            actions.insert(0, "approve")
        before = robot.proprio()
        finding = "alignment inconclusive" if not measured_failure else "measured rim clearance insufficient"
        review = robot.request_review(f"{finding}. Is the suspended basket inside the receiving pan rim? {note}", actions)
        action = review["action"]
        current = robot.proprio()
        if (not current["gripper_closed_cmd"] or current["gripper_width_m"] > .06
                or np.max(np.abs(np.subtract(current["arm_q"], before["arm_q"]))) > WAYPOINT_TOLERANCE_RAD
                or np.max(np.abs(np.subtract(current["base_pose_odom"], state["base_pose_odom"]))) > .01):
            return {"ok": False, "reason": "robot posture or grip changed during review; holding"}
        if action == "approve" and not measured_failure:
            break
        if action == "return":
            result = return_sieve(robot, approach, rim_z, base_at_pot, F_pot, F_in)
            if result["ok"]:
                result.update(ok=False, reason="reviewer requested return; sieve released without pouring")
            return result
        if action == "reposition":
            offset = np.asarray(review["offset_xy_m"], dtype=float)
            if offset.shape != (2,) or not 0 < np.linalg.norm(offset) <= .03:
                raise ValueError("invalid review offset")
            at = np.asarray(current["flange_pose_odom"])
            over = at.copy()
            over[:2, 3] += offset
            q = np.asarray(current["arm_q"])
            revised = planned_pour(q, current["base_pose_odom"], at, at, over, out_dir, dump_deg, rim_z)
            if revised is not None:
                adjustment, revised_tilt, revised_angles = revised
                base = K.planar(*current["base_pose_odom"])
                back = [approach[-1], *adjustment]
                clear = P.segment(approach[-1], q, rim_z)
                if clear and scene is not None:
                    clear = all(P.observed_path_clear(part, base, scene) for part in (back, revised_tilt))
                if clear:
                    if not stream_path(robot, adjustment, rim_z, skip_short=False):
                        return {"ok": False, "reason": "alignment adjustment tracking stopped"}
                    approach = [*approach, *adjustment]
                    tilt, angles = revised_tilt, revised_angles
                    if scene is not None and not empty_trial:
                        robot.save_checkpoint("pan_plan", approach=approach, tilt=tilt, angles=angles,
                                              pan_base=state["base_pose_odom"], pot_base=base_at_pot, pot_flange=F_pot,
                                              seated_flange=F_in, over_flange=over, basket=basket, axis=out_dir, rim_z=rim_z)
                    measured_failure = False
                    note = ""
                else:
                    note = "Adjustment failed path clearance."
            else:
                note = "Adjustment has no feasible pour path."
            if note:
                continue
        note = ""
        alignment = pan_aligned(robot, expected_xy, rim_z)
        measured_failure |= alignment is False
    if not stream_path(robot, tilt, rim_z, at_tip=True):
        return {"ok": False, "reason": "pour tracking stopped"}
    if not empty_trial and not rock_at_tip(robot, tilt, angles, rim_z):
        return {"ok": False, "reason": "tip rocking motion stopped, retaining grasp"}
    K.look(robot, ("pole",), tag="at_tip")
    emptied = empty_trial or visual_confirmation(robot, "Is the sieve empty with the pasta in the receiving pan?", may_return=True)
    if not stream_path(robot, tilt[::-1], rim_z, from_tip=True):
        return {"ok": False, "reason": "righting trajectory stopped"}
    result = return_sieve(robot, approach, rim_z, base_at_pot, F_pot, F_in)
    if result["ok"]:
        result.update(reason="empty sieve tipped and returned" if empty_trial else "poured and returned the sieve to the pot",
                      dump_deg=float(angles[-1]), basket_from_grasp_m=round(basket, 4))
    if result["ok"] and not emptied:
        result.update(ok=False, reason="sieve returned, empty basket unconfirmed at tip limit")
    return result


def return_sieve(robot, approach, rim_z, base_at_pot, F_pot, F_in):
    if not stream_path(robot, approach[::-1], rim_z, skip_short=False):
        return {"ok": False, "reason": "return tracking stopped"}
    returned = drive_to(robot, base_at_pot, "back_to_pot")
    if np.linalg.norm(np.asarray(returned["base_pose_odom"])[:2] - base_at_pot[:2]) > 0.015:
        return {"ok": False, "reason": "base did not return to the pot; retaining sieve"}
    if not K.move(robot, F_pot, 1, label="over_pot")["reached"]:
        return {"ok": False, "reason": "could not return over pot"}
    if not K.follow(robot, normal_arm_path(F_pot, F_in), 1)["reached"]:
        return {"ok": False, "reason": "set-down stalled; retaining grasp"}
    if not visual_confirmation(robot, "Is the mesh basket seated inside the pot with its rim supported?"):
        return {"ok": False, "reason": "seating unconfirmed, retaining grasp"}
    return release_seated(robot)
