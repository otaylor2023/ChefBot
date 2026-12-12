"""Survey the controls and capture a calibrated close view of a selected knob."""

import time
import numpy as np
import cookkit as K
import knob_path
import dial_view


def run(robot, stage="survey", knob_u=-1, knob_v=-1, neighbor_u=-1, neighbor_v=-1, wrist_limit_mm=15, contact_probe=False, increment_mm=20, force_limit_n=None, hold_force_n=None, turn_angle_deg=30., current_setting=None, target_setting=None, burner="front_right"):
    if force_limit_n is None:
        force_limit_n = 70 if stage == "set_level" else 50
    if stage == "set_level":
        from settings import set_level
        return set_level(robot, _at_target, run, burner, current_setting, target_setting, increment_mm, force_limit_n, hold_force_n)
    if stage in ("ready_grasp", "flipped_grasp"):
        from ready_grasp import run as ready_grasp
        return ready_grasp(robot, _at_target, flipped=stage == "flipped_grasp")
    if stage in ("press_turn_return", "press_switch_test"):
        from base_press import run as base_press
        if hold_force_n is None:
            hold_force_n = 50 if stage == "press_turn_return" else 0
        return base_press(robot, single_increment=True, increment_mm=float(increment_mm), force_limit_n=float(force_limit_n), turn_return=True,
                          switch_test=stage == "press_switch_test", hold_force_n=float(hold_force_n), fixed_press=True, turn_angle_deg=float(turn_angle_deg))
    if stage in ("base_press_held", "base_press_increment"):
        from base_press import run as base_press
        return base_press(robot, single_increment=stage == "base_press_increment", contact_probe=contact_probe,
                          increment_mm=float(increment_mm), force_limit_n=float(force_limit_n))
    if stage == "release_knob":
        f = K.flange(robot)
        robot.gripper_move(K.OPEN_W)
        for _ in range(35):
            time.sleep(.15)
            if robot.proprio()["gripper_width_m"]>.073:
                break
        else:
            return {"ok":False,"reason":"release unconfirmed"}
        f[:3,3] -= .065*f[:3,2]
        state = K.move(robot,f,0,label="clear_dial")
        return {"ok":bool(state["reached"]), "width_m":state["gripper_width_m"]}
    obs = K.look(robot, ("pole", "wrist"), tag="panel")
    if stage in ("deepen_grip", "deepen_from_open"):
        return deepen_grip(robot, obs["proprio"], stage == "deepen_from_open")
    if stage in ("press_held", "press_held_50n"):
        state = obs["proprio"]
        if not state["gripper_closed_cmd"] or not .005 < state["gripper_width_m"] < .035:
            return {"ok":False,"reason":"held knob required"}
        limit = float(wrist_limit_mm)
        if not 0 < limit <= 15:
            raise ValueError("wrist travel limit must be in (0, 15] mm")
        return press_only(robot, obs, held_trial=True, full_limit=stage == "press_held_50n",
                          wrist_limit_m=limit / 1000)
    if stage == "back_up":
        b = np.array(obs["proprio"]["base_pose_odom"])
        goal = b.copy()
        goal[:2] -= .08 * np.array([np.cos(b[2]), np.sin(b[2])])
        after = K.drive_base(robot, *goal, label="knob_standoff")
        K.look(robot, ("pole", "wrist"), tag="standoff")
        return {"ok": np.linalg.norm(np.array(after["base_pose_odom"])[:2]-goal[:2]).item() < .01}
    if stage == "survey":
        return {"ok": True}
    reviewed_flipped = stage == "reviewed_flipped_grasp"
    if reviewed_flipped:
        stage = "grasp_and_hold"
    if stage not in ("inspect", "approach", "pregrasp", "align_grip", "test_grasp", "turn_trial", "press_only", "grasp_and_hold", "resquare"):
        raise ValueError("unknown stove control stage")
    camera = "pole" if stage == "inspect" else "wrist"
    cam = obs["cameras"][camera]
    u, v = int(knob_u), int(knob_v)
    h, w = cam["depth"].shape
    if not (5 <= u < w-5 and 5 <= v < h-5):
        raise ValueError("select the knob center in the selected camera view")
    region = np.s_[v-5:v+6, u-5:u+6]
    valid = (cam["depth"][region] > (.08 if camera == "wrist" else .15)) & (cam["depth"][region] < 1.5)
    if valid.sum() < 30:
        return {"ok": False, "reason": "insufficient knob depth"}
    target = np.median(K.cloud(cam)[region][valid], axis=0)
    return _at_target(robot, stage, obs, target, neighbor_u, neighbor_v, insertion_goal=.014 if reviewed_flipped else None)


def _at_target(robot, stage, obs, target, neighbor_u=-1, neighbor_v=-1, insertion_goal=None, dial_deg=0., next_turn_deg=0.):
    if stage == "resquare":
        cam = obs["cameras"]["wrist"]
        h, w = cam["depth"].shape
        x, y = int(neighbor_u), int(neighbor_v)
        if not (5 <= x < w-5 and 5 <= y < h-5):
            raise ValueError("select the adjacent handle face")
        patch = np.s_[y-5:y+6, x-5:x+6]
        good = (cam["depth"][patch] > .08) & (cam["depth"][patch] < .5)
        if good.sum() < 30 or robot.proprio()["gripper_width_m"] < .073:
            return {"ok": False, "reason": "open hand and visible adjacent handle required"}
        across = np.median(K.cloud(cam)[patch][good], axis=0) - target
        across[2] = 0.
        f = K.flange(robot)
        axis = K.unit(np.cross(across, [0., 0., 1.]))
        axis *= np.sign(axis @ f[:3, 2])
        if not .07 < np.linalg.norm(across) < .13 or axis @ f[:3, 2] < .91:
            return {"ok": False, "reason": "unexpected dial row geometry", "row_m": across.tolist(), "axis_cosine": float(axis @ f[:3, 2])}
        rot = K.near_turn(robot, K.hand_frame(axis, across))
        pose = K.flange_for(rot, target - .045*axis, K.TIPS)
        if not K.move(robot, pose, 0, label="square_at_standoff")["reached"]:
            return {"ok": False, "reason": "square standoff not reached"}
        if K.flange(robot)[:3, 2] @ axis < .998:
            return {"ok": False, "reason": "square orientation unconfirmed"}
    if stage in ("test_grasp", "turn_trial", "press_only", "grasp_and_hold", "resquare"):
        f = K.flange(robot)
        tips = (f @ [0.,0.,K.TIPS,1.])[:3]
        axis = f[:3,2]
        travel = np.dot(target-tips,axis)
        lateral = target-tips-travel*axis
        if .015 < travel < .065 and .005 < np.linalg.norm(lateral) < .045:
            align = K.flange_for(f[:3,:3], target-travel*axis, K.TIPS)
            if not K.move(robot, align, label="align_at_standoff")["reached"]:
                return {"ok": False, "reason": "knob centering incomplete"}
            f = K.flange(robot)
            tips = (f @ [0.,0.,K.TIPS,1.])[:3]
            axis = f[:3,2]
            travel = np.dot(target-tips,axis)
            lateral = target-tips-travel*axis
        if not .015 < travel < .065 or np.linalg.norm(lateral) > .006:
            return {"ok": False, "reason": "target outside grasp approach", "travel": travel, "lateral": lateral.tolist()}
        before = K.baseline_force(robot)
        if before is None or not np.isfinite(before).all():
            return {"ok": False, "reason": "force feedback unavailable"}
        if insertion_goal is None:
            insertion_goal = .014 if stage == "resquare" else .016
        pose = K.flange_for(f[:3,:3], target+insertion_goal*axis, K.TIPS)
        # At 15 Hz these caps give 25 mm/s in free space and 12 mm/s
        # from 10 mm before the knob face through the final insertion.
        profile_step = obs["proprio"]["linear_step_limit_m"]
        if not np.isfinite(profile_step) or profile_step <= 0:
            return {"ok": False, "reason": "invalid linear speed"}
        free_step = min(profile_step, .025 / 15)
        contact_step = min(profile_step, .012 / 15)
        displacement = pose[:3, 3] - f[:3, 3]
        distance = np.linalg.norm(displacement)
        direction = displacement / distance
        slow_from = distance * (travel - .010) / (travel + insertion_goal)
        root_inv = K._root_inv(robot)
        waypoint = f.copy()
        commanded = measured = 0.
        for _ in range(int(np.ceil(distance / contact_step)) + 30):
            step = free_step if commanded < slow_from else contact_step
            end = slow_from if commanded < slow_from else distance
            # Keep a lagging wrist from accumulating a large outstanding move.
            commanded = max(commanded, min(end, commanded + step, measured + 2 * step))
            waypoint[:3, 3] = f[:3, 3] + commanded * direction
            row = K._arm_row(root_inv, waypoint, 0)
            state = robot.act_arm([row])["proprio"]
            wrench = np.asarray(state.get("ee_wrench_odom"), dtype=float)
            valid_force = wrench.ndim == 1 and wrench.size >= 3 and np.isfinite(wrench[:3]).all()
            force_change = float(np.linalg.norm(wrench[:3]-before)) if valid_force else None
            if force_change is None or force_change > 8.:
                K.move(robot, f, 0, label="withdraw")
                return {"ok": False, "reason": "contact during open-finger approach" if valid_force else "force feedback unavailable",
                        "force_change_n": force_change, "target_odom": target.tolist(),
                        "tip_to_face_mm": float(1000 * ((target - (np.asarray(state["flange_pose_odom"]) @ [0, 0, K.TIPS, 1])[:3]) @ axis))}
            actual = np.asarray(state["flange_pose_odom"])
            measured = float((actual[:3, 3] - f[:3, 3]) @ direction)
            if np.linalg.norm(actual[:3, 3] - pose[:3, 3]) < .003:
                break
        tips = (K.flange(robot) @ [0.,0.,K.TIPS,1.])[:3]
        insertion = np.dot(tips-target,axis)
        width = None
        status = {}
        turn = None
        if .003 < insertion < min(.019, insertion_goal+.003) and np.linalg.norm((tips-target)-insertion*axis) < .01:
            robot.gripper_grasp(10.)
            for _ in range(45):
                time.sleep(.15)
                state = robot.proprio()
                status = state.get("gripper_status") or {}
                if not status.get("busy") and status.get("result") in ("held", "empty", "failed", "refused"):
                    break
            width = state["gripper_width_m"]
            robot.log("knob grasp", status, width)
            pinch = K.look(robot, ("wrist","pole"), tag="pinch")
            if stage in ("grasp_and_hold", "resquare") and not status.get("busy") and status.get("result") == "held" and .005 < width < .035:
                return {"ok": True, "reason": "holding knob", "width_m": width, "insertion_m": float(insertion)}
            if stage == "press_only" and status.get("result") == "held" and .005 < width < .035:
                turn = press_only(robot, pinch)
            if stage == "turn_trial" and status.get("result") == "held" and .005 < width < .035:
                turn = trial_turn(robot, target, dial_view.observe_angle(pinch, target))
                if turn.get("retain_grasp"):
                    return turn
            robot.gripper_move(K.OPEN_W)
            for _ in range(35):
                time.sleep(.15)
                if robot.proprio()["gripper_width_m"] > .073:
                    break
            else:
                return {"ok":False,"reason":"release width unconfirmed"}
        K.move(robot,f,0,label="withdraw")
        if stage in ("turn_trial", "press_only"):
            K.look(robot, ("wrist","pole"), tag="after_return")
            return turn or {"ok": False, "reason": "knob grasp unconfirmed"}
        if stage in ("resquare", "grasp_and_hold"):
            return {"ok": False, "reason": "held grasp unconfirmed after approach", "width_m": width,
                    "retry_empty": status.get("result") == "empty" and not status.get("busy")}
        return {"ok": width is not None and .005 < width < .035, "width_m":width,
                "insertion_m":float(insertion),"tips":tips.tolist(),"target":target.tolist()}
    if stage == "align_grip":
        f = K.flange(robot)
        direction = f[:3, 2]
        tips = (f @ [0., 0., K.TIPS, 1.])[:3]
        if direction[2]**2 > .02 or np.linalg.norm(target-tips) > .12:
            return {"ok": False, "reason": "outside close alignment range"}
        # Pull straight away from the fascia before translating across it.
        back = f.copy()
        back[:3,3] -= max(0., .036 - np.dot(target-tips, direction))*direction
        if not K.move(robot, back, label="clear_knob")["reached"]:
            return {"ok": False, "reason": "retraction short"}
        pose = K.flange_for(f[:3,:3], target-.036*direction, K.TIPS)
        reached = K.move(robot, pose, label="center_fingers")["reached"]
        K.look(robot, ("wrist","pole"), tag="centered")
        return {"ok": bool(reached), "front": target.tolist()}
    if stage in ("pregrasp", "flipped_pregrasp"):
        state = obs["proprio"]
        base = K.planar(*state["base_pose_odom"])
        front = (np.linalg.inv(base) @ np.r_[target, 1.])[:3]
        flipped = stage == "flipped_pregrasp"
        planner = knob_path.flipped_pregrasp if flipped else knob_path.pregrasp
        planner_args = (np.array(state["arm_q"]), front, state["joint_step_limit_rad"])
        path = planner(*planner_args, dial_deg=dial_deg, next_turn_deg=next_turn_deg) if dial_deg or next_turn_deg else planner(*planner_args)
        if path is None:
            return {"ok": False, "reason": "no level approach", "target_root": front.tolist()}
        if state["gripper_width_m"] < .07:
            return {"ok": False, "reason": "open fingers required"}
        i = 1
        error = 0.
        while i < len(path):
            if knob_path.clearance(state["arm_q"], front) <= 0:
                return {"ok": False, "reason": "measured approach clearance exhausted", "target_root": front.tolist()}
            tracking_limit = .16 if np.max(np.abs(path[-1] - path[i])) > .20 else .13
            # Keep each batch inside the tracking bound, including existing lag.
            batch_size = max(1, min(6, int((tracking_limit - error) / state["joint_step_limit_rad"])))
            if tracking_limit == .13:
                batch_size = min(batch_size, 2)
            batch = path[i:i+batch_size]
            i += len(batch)
            tolerance = .045 if i == len(path) else min(.12, tracking_limit - state["joint_step_limit_rad"])
            state = robot.act_joints([q.tolist()+[0.] for q in batch])["proprio"]
            goal = batch[-1]
            for _ in range(4):
                error = np.max(np.abs(state["arm_q"] - goal))
                if error <= tolerance:
                    break
                if not np.isfinite(error) or error > tracking_limit:
                    return {"ok": False, "reason": "approach tracking stopped"}
                state = robot.act_joints([goal.tolist()+[0.]]*4)["proprio"]
            else:
                error = np.max(np.abs(state["arm_q"] - goal))
                if not np.isfinite(error) or error > tolerance:
                    return {"ok": False, "reason": "approach waypoint did not settle"}
        state = robot.act_joints([path[-1].tolist()+[0.]]*16)["proprio"]
        flange = np.array(state["flange_pose_odom"])
        tips = (flange @ [0., 0., K.TIPS, 1.])[:3]
        K.look(robot, ("pole", "wrist"), tag="pregrasp")
        offset = target - tips
        axial = offset @ flange[:3, 2]
        return {"ok": np.linalg.norm(tips - (target-(.080 if flipped else .045)*base[:3,0])).item() < .007,
                "within_wrist_alignment_range": bool(.025 < axial < .065 and
                    np.linalg.norm(offset-axial*flange[:3, 2]) < .045 and
                    flange[:3, 2] @ base[:3, 0] > .99),
                "front": target.tolist(), "tips": tips.tolist(),
                "planned_delta_deg": knob_path.available_turn(path[-1, 6], next_turn_deg)}
    if stage == "approach":
        base = K.planar(*obs["proprio"]["base_pose_odom"])
        r = K.near_turn(robot, K.hand_frame(base[:3, 0], base[:3, 1]))
        pose = K.flange_for(r, target - .045 * r[:, 2], along=K.TIPS)
        result = K.move(robot, pose, label="front_of_knob")
        K.look(robot, ("wrist", "pole"), tag="approach")
        return {"ok": bool(result["reached"]), "target_odom": target.tolist()}
    f = np.array(obs["proprio"]["flange_pose_odom"])
    mount = np.linalg.inv(f) @ obs["cameras"]["wrist"]["cam_to_odom"]
    # Face forward, 20 degrees down, to see the knob and the scale above it.
    base = K.planar(*obs["proprio"]["base_pose_odom"])
    forward = base[:3, 0]
    optical = np.cos(np.deg2rad(20))*forward - [0., 0., np.sin(np.deg2rad(20))]
    right = -base[:3, 1]
    view = K.pose(np.column_stack([right, np.cross(optical, right), optical]), target - .26*optical)
    result = K.move(robot, view @ np.linalg.inv(mount), label="inspect_knob")
    K.look(robot, ("wrist", "pole"), tag="knob")
    return {"ok": bool(result["reached"]), "target_odom": target.tolist()}


def trial_turn(robot, knob, initial_angle):
    """Brief clockwise excursion and measured return to the starting orientation."""
    samples = []
    for _ in range(5):
        _, force = K.force(robot)
        if force is None:
            return {"ok": False, "reason": "no baseline force"}
        samples.append(force)
        time.sleep(.07)
    force0 = np.median(samples, axis=0)
    start = K.flange(robot)
    axis = start[:3, 2]
    inv = K._root_inv(robot)
    advance = 0.
    force_change = None
    engaged = False
    force_limit_n = 80.0
    for command_mm in range(1, 11):
        pressed = start.copy()
        pressed[:3,3] += command_mm * .001 * axis
        row = K._arm_row(inv, pressed, 1)
        limit_hit = False
        for _ in range(3):
            state = robot.act_arm([row]*2)["proprio"]
            origin = np.asarray(state["flange_pose_odom"])
            advance = float((origin[:3,3]-start[:3,3]) @ axis)
            wrench = state.get("ee_wrench_odom")
            if wrench is None or not .005 < state["gripper_width_m"] < .035:
                limit_hit = True
                break
            delta = np.asarray(wrench[:3])-force0
            force_change = float(np.linalg.norm(delta))
            lateral = np.linalg.norm(delta-(delta@axis)*axis)
            if not np.isfinite(delta).all() or force_change >= force_limit_n or lateral >= 6. or advance > .007:
                limit_hit = True
                break
        robot.log("knob press", {"command_mm":command_mm,"advance_m":advance,"force_change_n":force_change})
        if limit_hit:
            break
        # A bounded diagnostic turn tests coupling directly. Wrist travel
        # includes gripper compliance and cannot identify the detent.
        if advance >= .0015 and 8. <= -float(delta @ axis) <= 14.:
            engaged = True
            break
    if not engaged:
        K.move(robot,start,1,cap=60,label="release_unconfirmed_push")
        return {"ok":False,"reason":"press unconfirmed; skipped turn","advance_m":advance,"force_change_n":force_change}
    # Keep the axial preload when switching from translation to rotation.
    compression = max(0., float((pressed[:3,3]-origin[:3,3]) @ axis))
    pivot = origin[:3,3] + (K.PADS+compression)*axis
    measured = []
    for degrees in range(2, 13, 2):
        rot = K.turn(axis,np.deg2rad(degrees)) @ origin[:3,:3]
        row = K._arm_row(inv,K.flange_for(rot,pivot),1)
        for _ in range(4):
            state, force = K.force(robot)
            if force is None or not .005 < state["gripper_width_m"] < .035:
                limit_hit = True
                break
            delta = force-force0
            if not np.isfinite(delta).all() or np.linalg.norm(delta)>=force_limit_n or np.linalg.norm(delta-(delta@axis)*axis)>=6.:
                limit_hit = True
                break
            state = robot.act_arm([row]*2)["proprio"]
            at = np.array(state["flange_pose_odom"])
            diff = K.Rotation.from_matrix(at[:3,:3] @ origin[:3,:3].T).as_rotvec()
            achieved = float(np.rad2deg(np.dot(diff,axis)))
            measured.append(achieved)
            if abs(achieved-degrees)<.8:
                break
        if limit_hit or abs(measured[-1]-degrees)>3.5:
            break
    turned = K.look(robot, ("pole","wrist"), tag="turned")
    K.move(robot,origin,1,cap=60,label="return_knob")
    K.move(robot,start,1,cap=60,label="release_push")
    at = K.flange(robot)
    turned_angle = dial_view.observe_angle(turned, knob)
    dial_delta = None if initial_angle is None or turned_angle is None else (turned_angle - initial_angle + 90) % 180 - 90
    robot.log("dial movement relative to panel (deg)", dial_delta)
    off = float(np.rad2deg(K.Rotation.from_matrix(at[:3,:3] @ start[:3,:3].T).magnitude()))
    if off>3 or np.linalg.norm(at[:3,3]-start[:3,3])>.008:
        return {"ok":False,"needs_review":True,"retain_grasp":True,"reason":"return pose unconfirmed; retaining grasp","angle_error_deg":off,"wrist_angles_deg":measured}
    return {"ok": False, "needs_review": True,
            "reason": "verify knob movement and OFF on the physical dial after release",
            "wrist_angles_deg": measured, "dial_change_deg": dial_delta, "return_error_deg": off}

def deepen_grip(robot, state, from_open):
    """Regrasp 6 mm farther along the current handle, keeping the wrist square."""
    if from_open and state["gripper_width_m"] < .073:
        return {"ok": False, "reason": "open fingers required"}
    if not from_open and (not state["gripper_closed_cmd"] or not .005 < state["gripper_width_m"] < .035):
        return {"ok": False, "reason": "held knob required"}
    start = K.flange(robot)
    axis = start[:3, 2]
    robot.gripper_move(K.OPEN_W)
    for _ in range(35):
        time.sleep(.15)
        if robot.proprio()["gripper_width_m"] > .073:
            break
    else:
        return {"ok": False, "reason": "release unconfirmed"}
    baseline = K.baseline_force(robot)
    if baseline is None or not np.isfinite(baseline).all():
        return {"ok": False, "reason": "force baseline unavailable"}
    tip = np.array([0., 0., K.TIPS, 1.])
    advance = 0.
    last_distance = 0.
    for distance in (.002, .004, .006, .006):
        pose = start.copy()
        tracking_error = np.clip(last_distance - advance, 0., .002)
        pose[:3, 3] += (distance + tracking_error) * axis
        K.move(robot, pose, 0, tol_m=.0005, cap=25, label="advance_open_pads")
        _, force = K.force(robot)
        if force is None or not np.isfinite(force).all() or np.linalg.norm(force-baseline) > 8:
            K.move(robot, start, 0, label="withdraw_open_pads")
            return {"ok": False, "reason": "contact during regrasp"}
        advance = float(((K.flange(robot) - start) @ tip)[:3] @ axis)
        last_distance = distance
        if advance >= .0057:
            break
    delta = ((K.flange(robot) - start) @ tip)[:3]
    advance = float(delta @ axis)
    if abs(advance-.006) > .0015 or np.linalg.norm(delta-advance*axis) > .003:
        K.move(robot, start, 0, label="withdraw_open_pads")
        return {"ok": False, "reason": "tip position unconfirmed", "advance_m": advance}
    robot.gripper_grasp(10.)
    for _ in range(45):
        time.sleep(.15)
        state = robot.proprio()
        status = state.get("gripper_status") or {}
        if not status.get("busy") and status.get("result") in ("held", "empty", "failed", "refused"):
            break
    K.look(robot, ("wrist", "pole"), tag="deeper_grip")
    width = state["gripper_width_m"]
    return {"ok": status.get("result") == "held" and .005 < width < .035,
            "grip": status, "advance_m": advance, "width_m": width}


def press_only(robot, pinch, held_trial=False, full_limit=False, wrist_limit_m=.007):
    """Measure a straight axial push with the flange orientation held fixed."""
    samples = []
    for _ in range(5):
        _, force = K.force(robot)
        if force is None:
            return {"ok": False, "reason": "no force baseline"}
        samples.append(force)
        time.sleep(.07)
    baseline = np.median(samples, axis=0)
    start = K.flange(robot)
    axis = start[:3, 2]
    inv = K._root_inv(robot)
    reason = "travel limit"
    axial = lateral = advance = 0.
    state = robot.proprio()
    base_start = np.asarray(state["base_pose_odom"][:2])
    command_limit_mm = 20 if held_trial else 12
    resultant_limit_n = 50 if held_trial else 25
    axial_target_n = 31 if held_trial else 22
    final_target_ticks = 0
    previous = None
    for mm in np.arange(.5, command_limit_mm+.1, .5):
        pose = start.copy()
        # Recover up to 4 mm of axial base retreat, without steering or twisting.
        retreat = float((base_start - np.asarray(state["base_pose_odom"][:2])) @ axis[:2])
        compensation = float(np.clip(retreat, 0, .004)) if held_trial else 0.
        pose[:3, 3] += (.001 * mm + compensation) * axis
        row = K._arm_row(inv, pose, 1)
        done = False
        final_hold = full_limit and mm == command_limit_mm
        ticks = round(5 * K.HZ) if final_hold else 6
        for tick in range(0, ticks, 2):
            batch = min(2, ticks - tick)
            state = robot.act_arm([row]*batch)["proprio"]
            if final_hold:
                final_target_ticks += batch
            wrench = state.get("ee_wrench_odom")
            if wrench is None or not .005 < state["gripper_width_m"] < .035:
                reason, done = "grip or force feedback lost", True
                break
            delta = np.asarray(wrench[:3]) - baseline
            advance = float((np.asarray(state["flange_pose_odom"])[:3,3]-start[:3,3]) @ axis)
            axial = -float(delta @ axis)
            lateral = float(np.linalg.norm(delta+axial*axis))
            if not np.isfinite(delta).all() or lateral >= 6 or np.linalg.norm(delta) >= resultant_limit_n or advance >= wrist_limit_m:
                reason, done = "force or travel bound", True
                break
            if held_trial and previous is not None:
                old_force, old_advance = previous
                if axial > old_force+5 and advance-old_advance < .00025:
                    reason, done = "load rising without forward progress", True
                    break
            if not full_limit and axial >= axial_target_n:
                reason, done = "axial target reached", True
                break
        previous = (axial, advance)
        robot.log("axial press sample", float(mm), axial, lateral, advance)
        if done:
            break
        if final_hold:
            reason = "final target held for five seconds"
    loaded = None
    try:
        if reason in ("axial target reached","travel limit","final target held for five seconds"):
            loaded = robot.observe(["wrist"])
    finally:
        K.move(robot,start,1,cap=60,label="unload_knob")
    if loaded is not None:
        for label,obs in (("before_press",pinch),("loaded",loaded)):
            cam = obs["cameras"]["wrist"]
            robot.save_image(label,cam["rgb"])
            robot.save_checkpoint(label, depth=np.nan_to_num(cam["depth"]), K=cam["K"], cam_to_odom=cam["cam_to_odom"])
    return {"ok":False,"needs_review":True,"knob_depression_confirmed":False,
            "force_target_reached":reason=="axial target reached","reason":reason,"axial_n":axial,
            "lateral_n":lateral,"wrist_advance_m":advance,"final_target_s":final_target_ticks/K.HZ}
