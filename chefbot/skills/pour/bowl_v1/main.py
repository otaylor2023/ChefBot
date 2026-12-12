"""Grasp the near rim of an upright bowl, pour over its far lip, then replace it."""
import cv2
import numpy as np
import cookkit as K
import bowl_motion as M


def held(p):
    return (p["gripper_closed_cmd"] and (p.get("gripper_status") or {}).get("result") == "held"
            and K.EMPTY_W <= p["gripper_width_m"] < K.OPEN_W - .005)


RIM_OPEN_M = .038
PAD_DEPTH_M = .009


def lowest_hand_z(flange):
    # Bounding boxes expressed along jaw travel, across the pads, and along the flange.
    R = flange[:3, :3]
    jaw = K.closing_dir(R)
    across = np.cross(R[:, 2], jaw)
    def bottom(half_width, half_depth, end):
        return (flange[2, 3] + end * R[2, 2]
                - half_width * abs(jaw[2]) - half_depth * abs(across[2]))
    return min(bottom(RIM_OPEN_M / 2 + .012, .013, .148), bottom(.105, .035, .092))


def refine_rim(cam, center, radius):
    # Project candidate horizontal rims into the close image and score the
    # visible contour around the full circumference, including the grasp side.
    gray = cv2.cvtColor(cam["rgb"], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 12, 35)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    T = np.linalg.inv(cam["cam_to_odom"])
    angles = np.linspace(0., 2*np.pi, 72, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
    best = None
    for dx in np.arange(-.028, .029, .004):
        for dy in np.arange(-.028, .029, .004):
            candidate = center + [dx, dy, 0.]
            for r in np.arange(max(.034, radius-.014), radius+.015, .003):
                points = (candidate + r*ring) @ T[:3,:3].T + T[:3,3]
                pixels = points @ cam["K"].T
                uv = np.rint(pixels[:,:2] / pixels[:,2:]).astype(int)
                visible = ((uv[:,0] >= 0) & (uv[:,0] < gray.shape[1]) &
                           (uv[:,1] >= 0) & (uv[:,1] < gray.shape[0]) & (points[:,2] > .05))
                if visible.sum() < 48:
                    continue
                u, v = uv[visible].T
                hits = int(np.sum(distance[v,u] < 2.))
                score = hits - 80*np.hypot(dx, dy)
                if hits >= 40 and (best is None or score > best[0]):
                    best = score, candidate, r
    return best


def select_bowl(robot, query, obs, dest, index):
    # Detections from two cameras may describe the same bowl. The pan itself
    # is also frequently classified as a bowl in this kitchen.
    bowls = []
    for candidate in K.find(robot, query, obs, all_candidates=True):
        rim = K.container_geometry(candidate)
        center = np.asarray(rim["center"][:2])
        if np.linalg.norm(center - dest["center"][:2]) <= rim["radius"] + dest["radius"]:
            continue
        if .035 <= rim["radius"] <= .15 and all(
            np.linalg.norm(center - b["center"][:2]) > min(b["radius"], rim["radius"]) for b in bowls):
            bowls.append(rim)
    base = np.asarray(obs["proprio"]["base_pose_odom"][:2])
    bowls.sort(key=lambda b: np.linalg.norm(b["center"][:2] - base))
    return bowls[index] if 0 <= index < len(bowls) else None


def lip_position(center, axis, half_span, angle, final_angle):
    # Sweep while food is likely to slide, easing at either end of the central strip.
    progress = np.clip((angle / final_angle - .25) / .65, 0., 1.)
    eased = progress**2 * (3. - 2. * progress)
    return center + axis * half_span * (1. - 2. * eased)


def bowl_rose(robot, reference, before, after, center, radius, lift_m):
    # Track visible bowl edges that were present before the hand entered the frame.
    cam = reference["cameras"]["pole"]
    T = np.linalg.inv(cam["cam_to_odom"])
    def project(xyz):
        uv = (xyz @ T[:3,:3].T + T[:3,3]) @ cam["K"].T
        return uv[..., :2] / uv[..., 2:]
    angles = np.linspace(0., 2*np.pi, 64, endpoint=False)
    ring = radius * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(64)))
    outline = project(np.vstack((center + ring, center + .65*ring - [0,0,.035])))
    frames = [cv2.cvtColor(view["cameras"]["pole"]["rgb"], cv2.COLOR_RGB2GRAY)
              for view in (reference, before, after)]
    mask = np.zeros_like(frames[0])
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(outline).astype(np.int32)), 255)
    points = cv2.goodFeaturesToTrack(frames[0], 90, .008, 3, mask=mask)
    if points is None or len(points) < 4:
        robot.log("too few visible bowl features before grasp")
        return False
    stable, status, _ = cv2.calcOpticalFlowPyrLK(frames[0], frames[1], points, None)
    valid = status.ravel().astype(bool) & (np.linalg.norm(stable-points, axis=2).ravel() < 3.)
    stable = stable[valid]
    if len(stable) < 4:
        robot.log("visible bowl features after hand approached", len(stable))
        return False
    moved, status, _ = cv2.calcOpticalFlowPyrLK(frames[1], frames[2], stable, None)
    delta = (moved-stable).reshape(-1, 2)
    expected = project(center+[0,0,lift_m]) - project(center)
    consistent = status.ravel().astype(bool) & (np.linalg.norm(delta-expected, axis=1) < max(3., .35*np.linalg.norm(expected)))
    robot.log("bowl edge features following test lift", int(consistent.sum()), "of", len(stable))
    return consistent.sum() >= max(4, .45*len(stable))


def stable_grasp(robot, state):
    widths = []
    for _ in range(24):
        status = state.get("gripper_status") or {}
        if held(state) and not status.get("busy"):
            widths.append(state["gripper_width_m"])
            widths = widths[-6:]
            if len(widths) == 6 and max(widths) - min(widths) <= .0005:
                return state
        else:
            widths.clear()
            if not status.get("busy") and status.get("result") in ("empty", "error", "refused"):
                break
        state = K.hold(robot, .3, 1)
    return None


def review_grasp(robot, phase):
    while True:
        before = robot.proprio()
        status = before.get("gripper_status") or {}
        reply = robot.request_review(
            f"{phase}. Finger width {1000 * before['gripper_width_m']:.1f} mm, status {status}. "
            "Inspect the rim in both views. Approve continues once the grip settles. "
            "Retry refreshes both views. Choose retract_empty when the fingers are visibly empty and clear of the rim. "
            "Choose return only for a bowl still in the hand that needs to be put down.",
            ["approve", "retry", "return", "retract_empty"], cameras=("pole", "wrist"))
        current = robot.proprio()
        if (np.max(np.abs(np.subtract(current["arm_q"], before["arm_q"]))) > .04 or
                np.max(np.abs(np.subtract(current["base_pose_odom"], before["base_pose_odom"]))) > .01):
            raise RuntimeError("posture changed during bowl review; holding")
        if reply["action"] == "retract_empty":
            return "retract_empty"
        if reply["action"] == "return":
            return None
        confirmed = stable_grasp(robot, current)
        if reply["action"] == "approve" and confirmed is not None:
            return confirmed


def retract_empty(robot):
    # Keep the current wrist orientation and XY above the missed grasp.
    clear = K.lift(robot, .08, 1, label="clear_empty_hand")["reached"]
    if clear:
        K.open_hand(robot)
    return {"ok": False, "reset": clear, "reason": "empty grasp; retracted" if clear else "empty hand retraction incomplete"}


def supported_release(robot, high, rest=None):
    # With no rest pose, we are still at the original grasp, before any lift.
    if rest is not None:
        K.move(robot, rest, 1, label="bowl_down")
        while True:
            before = robot.proprio()
            reply = robot.request_review(
                "Inspect the bowl base and the counter. Approve opening only when the bowl is resting "
                "on the counter. Retry refreshes the views with the fingers closed.",
                ["approve", "retry"], cameras=("pole", "wrist"))
            now = robot.proprio()
            if (reply["action"] == "approve" and now["gripper_closed_cmd"]
                    and np.max(np.abs(np.subtract(now["arm_q"], before["arm_q"]))) < .04
                    and np.max(np.abs(np.subtract(now["base_pose_odom"], before["base_pose_odom"]))) < .01):
                break
    opened = K.open_hand(robot, width=RIM_OPEN_M)
    for _ in range(10):
        if opened["gripper_width_m"] >= RIM_OPEN_M - .003 and not opened["gripper_closed_cmd"]:
            break
        opened = K.hold(robot, .35, 0)
    else:
        return False
    if not K.move(robot, high, 0)["reached"]:
        return False
    K.open_hand(robot)
    return True


def run(robot, bowl="ingredient bowl", pan="frying pan", angle_deg=120., hold_s=1.5, force_n=25., bowl_index=0, motion="joints"):
    if motion not in ("joints", "cartesian"):
        return {"ok": False, "reason": "unknown motion mode"}
    if not 45 <= angle_deg <= 135 or not 0 <= hold_s <= 10:
        return {"ok": False, "reason": "invalid pour angle or hold time"}
    if robot.proprio()["gripper_closed_cmd"]:
        return {"ok": False, "reason": "open empty hand required"}
    obs = K.look(robot, tag="serving_area")
    dest = K.find_pan(robot, pan, dict(obs, cameras={"pole": obs["cameras"]["pole"]}))
    source = select_bowl(robot, bowl, obs, dest, bowl_index) if dest else None
    if source is None:
        return {"ok": False, "reason": "bowl and pan must both be located"}
    center, target = (np.array(r["center"]) for r in (source, dest))
    radius = source["radius"]
    edge = refine_rim(obs["cameras"]["wrist"], center, radius)
    if edge is not None:
        _, center, radius = edge
        robot.log("wrist rim fit", center.tolist(), radius)

    if not .035 <= radius <= .15 or dest["radius"] <= .05 or np.linalg.norm(center[:2]-target[:2]) <= radius + dest["radius"]:
        return {"ok": False, "reason": "source and destination rims ambiguous"}
    # Compensate for the observed rightward landing of pasta using the pole view.
    image_right = obs["cameras"]["pole"]["cam_to_odom"][:2, 0]
    landing_center = target.copy()
    landing_center[:2] -= min(.020, .15 * dest["radius"]) * K.unit(image_right)
    half_span = min(.035, .24 * dest["radius"])
    final_angle = np.deg2rad(angle_deg)
    base = np.asarray(obs["proprio"]["base_pose_odom"][:2])
    up = np.array([0., 0., 1.])
    counter = K.surface_below(robot, center, obs, radius_m=radius + .09, exclude_r=radius + .015)
    if counter is None:
        return {"ok": False, "reason": "counter height unavailable"}
    for yaw, side in ((-20., 90.), (-35., 70.), (-10., 65.), (-40., 90.), (0., 90.), (-25., 110.), (-50., 60.), (-50., 90.)):
        away = K.turn(up, np.deg2rad(yaw)) @ K.unit(np.r_[target[:2]-base, 0.])
        pole = obs["cameras"]["pole"]["cam_to_odom"][:3, 3]
        if np.dot(target-pole, away) <= .05:
            continue
        axis = np.cross(up, away)
        # Approach the rim obliquely, keeping the closing direction radial.
        # This leaves wrist rotation available for the far-lip pour.
        radial = K.turn(up, np.deg2rad(side)) @ away
        roll = 25. if yaw == -50. else 20.
        initial_lean = 0. if yaw == -50. else -30.
        R = K.turn(np.cross(up, radial), np.deg2rad(initial_lean)) @ K.turn(radial, np.deg2rad(roll)) @ K.down_frame(radial)
        pads = center - (radius - .005)*radial - PAD_DEPTH_M*up
        robot.log("bowl rim geometry", source, "pan", dest, "grasp", pads.tolist())
        rest = K.flange_for(R, pads)
        raise_by = max(0., counter + .007 - lowest_hand_z(rest))
        for lean in (-25., -20., -15., 0.):
            if raise_by <= .002:
                break
            R = K.turn(np.cross(up, radial), np.deg2rad(lean)) @ K.turn(radial, np.deg2rad(20.)) @ K.down_frame(radial)
            rest = K.flange_for(R, pads)
            raise_by = max(0., counter + .007 - lowest_hand_z(rest))
        if raise_by > .002:
            continue
        rest[2, 3] += raise_by
        robot.log("counter height, grasp raise, open hand clearance (m)", counter, raise_by, lowest_hand_z(rest)-counter)
        robot.log("planned pad depth below rim (mm)", round(1000*(PAD_DEPTH_M - raise_by), 1))
        high = rest.copy()
        high[2, 3] += .10
        if motion == "joints":
            root = np.linalg.inv(K.planar(*obs["proprio"]["base_pose_odom"]))
            seed = M.solve(root @ high, np.array(obs["proprio"]["arm_q"]), 2.6)
            offset = center + radius*away - rest[:3, 3]
            preflight = None
            for extra_height in (.05, .09, .11, .14):
                pivot = landing_center + (max(.03, center[2] - source["bottom"]) + .04 + extra_height)*up
                for sweep_sign in (1., -1.):
                    trial = []
                    for a in np.linspace(0., np.deg2rad(angle_deg), int(np.ceil(angle_deg/5)) + 1):
                        rot = K.turn(axis, a)
                        lip = lip_position(pivot, axis, half_span * sweep_sign, a, final_angle)
                        trial.append(root @ K.pose(rot @ R, lip - rot @ offset))
                    if seed is not None:
                        preflight = M.plan(seed, trial, counter)
                    if preflight is not None:
                        break
                if preflight is not None:
                    break
            if preflight is None:
                continue
        break
    else:
        return {"ok": False, "reason": "no full pour path with counter clearance"}
    start = K.flange(robot)
    start[2, 3] = max(start[2, 3], high[2, 3])
    K.open_hand(robot, width=RIM_OPEN_M)
    for _ in range(12):
        opened = K.hold(robot, .25, 0)
        if abs(opened["gripper_width_m"] - RIM_OPEN_M) < .003:
            break
    if abs(robot.proprio()["gripper_width_m"] - RIM_OPEN_M) > .003:
        return {"ok": False, "reason": "rim approach opening unconfirmed"}
    approaches = (start, high, rest)
    if motion == "joints":
        initial = np.array(robot.proprio()["arm_q"])
        base_frame = np.linalg.inv(root)
        approach = np.linspace(initial, seed, 65)
        if min(lowest_hand_z(base_frame @ M.fk(q)) for q in approach) < counter + .007:
            return {"ok": False, "reason": "pregrasp path too low"}
        if not M.stream(robot, approach, lambda state: not state["gripper_closed_cmd"], grip=0.):
            return {"ok": False, "reason": "pregrasp joint tracking"}
        approaches = (rest,)
    for pose in approaches:
        if not K.move(robot, pose, 0, label="bowl_rim")["reached"]:
            return {"ok": False, "reason": "bowl rim not reached"}
    K.hold(robot, .5, 0)
    grip = stable_grasp(robot, K.grasp(robot, force_n))
    if grip is None:
        grip = review_grasp(robot, "Rim grasp unconfirmed before the test lift")
    elif motion == "joints" and grip["gripper_width_m"] > .008:
        grip = review_grasp(robot, "Wider than the recorded seated grasps. Confirm the rim is between both pads before lifting")
    if grip == "retract_empty":
        return retract_empty(robot)
    if grip is None:
        clear = supported_release(robot, high)
        return {"ok": False, "reset": clear, "reason": "reviewer requested release at source"}
    robot.log("bowl grip", grip["gripper_width_m"], grip.get("gripper_status"))
    rest = K.flange(robot)
    far_lip = center + radius*away
    pivot_offset = far_lip - rest[:3, 3]
    height = max(.03, center[2] - source["bottom"])
    pivot = landing_center + (height + .04 + (extra_height if motion == "joints" else 0.))*up
    high = rest.copy()
    high[2, 3] = rest[2, 3] + .10 if motion == "joints" else max(rest[2, 3]+.10, pivot[2]-pivot_offset[2])
    if motion != "joints":
        sweep_sign = 1.
    def tipped(angle):
        rot = K.turn(axis, angle)
        lip = lip_position(pivot, axis, half_span * sweep_sign, angle, final_angle)
        return K.pose(rot @ rest[:3, :3], lip - rot @ pivot_offset)
    def move(pose, label):
        p = K.move(robot, pose, 1, label=label)
        return p["reached"] and held(p)
    # Check the wrist camera's predicted position along the actual lip-pivot arc.
    wrist_local = np.linalg.inv(np.array(obs["proprio"]["flange_pose_odom"])) @ obs["cameras"]["wrist"]["cam_to_odom"]
    angles = np.linspace(0., np.deg2rad(angle_deg), int(np.ceil(angle_deg/5))+1)
    path = [tipped(a) for a in angles]
    lips = [lip_position(pivot, axis, half_span * sweep_sign, a, final_angle) for a in angles]
    robot.log("pour lip endpoints (m)", lips[0].tolist(), lips[-1].tolist(), "pan radius", dest["radius"])
    if any(np.linalg.norm((F @ wrist_local)[:2, 3]-lip[:2]) < .045 and
           (F @ wrist_local)[2, 3] <= pivot[2]+.02 for F, lip in zip(path, lips)):
        K.open_hand(robot, width=RIM_OPEN_M)
        K.move(robot, high, 0)
        return {"ok": False, "reason": "wrist camera inside predicted pour stream"}
    proof = rest.copy()
    proof[2, 3] += .035
    if motion == "joints":
        before = K.look(robot, ("pole",), tag="rim_gripped")
    lifted = move(proof, "test_lift")
    settled = K.hold(robot, .6, 1)
    lifted = lifted and held(settled) and abs(settled["gripper_width_m"] - grip["gripper_width_m"]) <= .002
    reason = "rim grip lost on test lift"
    if lifted and motion == "joints":
        after = K.look(robot, ("pole",), tag="rim_lifted")
        height_change = np.array(settled["flange_pose_odom"])[2,3] - rest[2,3]
        lifted = bowl_rose(robot, obs, before, after, center, radius, height_change)
        reason = "pole camera could not confirm the bowl rose"
    if not lifted:
        confirmed = review_grasp(robot, reason + ". Check that the bowl is lifted and seated")
        if confirmed == "retract_empty":
            return retract_empty(robot)
        if confirmed is None:
            clear = supported_release(robot, high, rest)
            return {"ok": False, "reset": clear, "reason": "reviewer requested set-down and release"}
    if not move(high, "lift_upright"):
        return {"ok": False, "reason": "upright lift incomplete"}
    if motion == "joints":
        preferred_sign = sweep_sign
        while True:
            sweep_sign = preferred_sign
            path = [tipped(a) for a in angles]
            state = robot.proprio()
            root = np.linalg.inv(K.planar(*state["base_pose_odom"]))
            if not held(state):
                return {"ok": False, "reason": "grip changed before pour planning"}
            qs = np.array(state["arm_q"])
            if np.max(abs(M.fk(qs) - root @ np.array(state["flange_pose_odom"]))) > .025:
                robot.log("kinematic frame mismatch", float(np.max(abs(M.fk(qs) - root @ np.array(state["flange_pose_odom"])))))
                diagnostics = {"kinematic frame mismatch": 1}
                plan = None
            else:
                diagnostics = {}
                plan = M.plan(qs, [root @ pose for pose in path], counter, preflight, diagnostics)
                if plan is None:
                    sweep_sign *= -1.
                    path = [tipped(a) for a in angles]
                    # Reversing lateral translation moves the camera and lip together,
                    # preserving their relative geometry throughout the tilt.
                    plan = M.plan(qs, [root @ pose for pose in path], counter, diagnostics=diagnostics)
                robot.log("pour planner", "sweep sign", sweep_sign, "rejected candidates", diagnostics)
            if plan is not None:
                break
            review = robot.request_review(
                f"No verified pour path. Planner findings: {diagnostics}. "
                "Retry checks the current arm pose again. Return sets the bowl down.",
                ["retry", "return"], cameras=("pole", "wrist"))
            if review["action"] == "return":
                break
        completed_tilt, last_reached = False, 0
        if plan is not None:
            carry, arc, margin = plan
            robot.log("planned pour joint margin (deg)", round(float(np.rad2deg(margin)), 1))
            robot.log("planned links 5-7 clearance (mm)", round(1000 * M.path_gap([*carry, *arc], counter), 1))
            for segment, label in ((carry, "carry"), (arc, "tilt")):
                if not M.stream(robot, segment, held, surface_z=counter):
                    return {"ok": False, "reason": "joint tracking or grip lost during " + label}
            state = robot.proprio()
            R_actual = np.array(state["flange_pose_odom"])[:3, :3]
            vertical = R_actual @ rest[:3, :3].T @ up
            measured = float(np.rad2deg(np.arctan2(vertical @ away, vertical @ up)))
            robot.log("measured wrist tilt (deg)", measured)
            completed_tilt = abs(measured - angle_deg) < 3.
            last_reached = len(path) - 1
            if not held(K.hold(robot, hold_s, 1)):
                return {"ok": False, "reason": "rim grip lost during pour hold"}
            if not M.stream(robot, arc[::-1], held, surface_z=counter) or not M.stream(robot, carry[::-1], held, surface_z=counter):
                return {"ok": False, "reason": "joint return incomplete"}
        else:
            robot.log("no continuous joint solution; returning upright bowl")
    else:
        if not move(path[0], "lip_over_pan"):
            return {"ok": False, "reason": "upright carry incomplete"}
        # Ease into and out of a continuous arc. Sample tracking without settling at each point.
        ticks = max(12, int(np.ceil(angle_deg / 16. * K.HZ)))
        phase = np.linspace(0., 1., ticks + 1)
        angles = np.deg2rad(angle_deg) * (3 * phase**2 - 2 * phase**3)
        path = [tipped(a) for a in angles]
        last_reached = 0
        for end in range(6, ticks + 6, 6):
            end = min(end, ticks)
            state = K.follow(robot, path[last_reached + 1:end + 1], 1, settle=False)
            if not held(state):
                return {"ok": False, "reason": "rim grip lost during tilt"}
            actual = np.asarray(state["flange_pose_odom"])
            if np.linalg.norm(actual[:3, 3] - path[end][:3, 3]) > .035 or np.linalg.norm(actual[:3, :3] - path[end][:3, :3]) > .40:
                break
            last_reached = end
        completed_tilt = last_reached == ticks and move(path[-1], "full_tilt")
        if completed_tilt and not held(K.hold(robot, hold_s, 1)):
            return {"ok": False, "reason": "rim grip lost during pour hold"}
        if not move(path[last_reached], "start_return"):
            return {"ok": False, "reason": "return start unreachable"}
        for start_index in range(last_reached, 0, -6):
            state = K.follow(robot, path[max(0, start_index - 6):start_index][::-1], 1, settle=False)
            if not held(state):
                return {"ok": False, "reason": "rim grip lost during return"}
        if not move(path[0], "upright_over_pan"):
            return {"ok": False, "reason": "upright return incomplete"}
    if not move(high, "above_source"):
        return {"ok": False, "reason": "source return incomplete; holding bowl"}
    clear = supported_release(robot, high, rest)
    return {"ok": completed_tilt and clear, "reset": clear,
            "reason": "bowl replaced" if completed_tilt else "tilt fell short; bowl replaced",
            "angle_deg": measured if motion == "joints" and plan is not None else float(np.rad2deg(angles[last_reached]))}
