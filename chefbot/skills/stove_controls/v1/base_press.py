"""Press along the held wrist axis using the base alone or coordinated arm and base motion."""
import numpy as np

TURN_STALL_TICKS = 45  # Three seconds at the control rate of 15 Hz.
TURN_PROGRESS_DEG = .25
TURN_ENTRY_INWARD_N = 40.0
TURN_ENTRY_TRAVEL_M = .005  # Forward flange travel in odometry from the start of this press.

FIXED_PRESS_M = .015  # Per actuator, from the pose at the start of this press.
MAX_TURN_PRESS_TRIM_M = .003  # Additional arm extension; the base keeps its original target.
PRESS_SPEED_FRACTION = .03  # Loaded motion, relative to the selected arm translation rate.

def run(robot, single_increment=False, contact_probe=False, increment_mm=20, force_limit_n=50, turn_return=False, switch_test=False, hold_force_n=0, fixed_press=False, turn_angle_deg=30., setting_delta=None):
    sign = 1.
    if setting_delta is not None:
        turn_angle_deg = abs(setting_delta)
        sign = float(np.sign(setting_delta))
    max_turn_deg = 270 if setting_delta is not None else 180
    if not 0 < turn_angle_deg <= max_turn_deg:
        raise ValueError(f"turn_angle_deg must be greater than 0 and at most {max_turn_deg}")
    if fixed_press and not turn_return:
        raise ValueError("fixed dual press requires the coordinated arm and base stage")
    if not 0 < force_limit_n <= 80:
        raise ValueError("base press force limit must be greater than 0 N and at most 80 N")
    if not 0 < increment_mm <= 50:
        raise ValueError("base press increment must be greater than 0 mm and at most 50 mm")
    required_force_n = hold_force_n if fixed_press else hold_force_n + 3
    if hold_force_n and not (turn_return and TURN_ENTRY_INWARD_N <= hold_force_n <= 60
                             and required_force_n < force_limit_n):
        raise ValueError("force hold requires a turn trial and a target of 40–60 N below the force limit (including the ±3 N band for adaptive hold)")
    state = robot.proprio()
    if turn_return:
        turn_step_deg = float(np.degrees(state["angular_step_limit_rad"]))
        if not np.isfinite(turn_step_deg) or turn_step_deg <= 0:
            raise ValueError("angular step must be finite and positive")
        # Allow three additional seconds for tracking on each leg at 15 Hz.
        turn_leg_ticks = int(np.ceil(turn_angle_deg / turn_step_deg)) + 45
    base = np.asarray(state["base_pose_odom"], dtype=float)
    flange = np.asarray(state["flange_pose_odom"], dtype=float)
    axis = flange[:3, 2]
    direction = axis[:2]
    if not np.isfinite(base).all() or not np.isfinite(flange).all():
        return {"ok": False, "reason": "non-finite starting pose"}
    if abs(axis[2]) > .1:
        return {"ok": False, "reason": "press axis tilted from horizontal",
                "tilt_deg": float(np.degrees(np.arcsin(np.clip(axis[2], -1., 1.)))),
                "max_abs_tilt_deg": float(np.degrees(np.arcsin(.1)))}
    direction = direction / np.linalg.norm(direction)
    base_m = wrist_m = peak_n = 0.
    limit_m = increment_mm / 1000 if single_increment else .020
    wrist_travel_limit_m = .040 if turn_return else .020
    if contact_probe:
        limit_m = min(limit_m, .008)
    last_tick = max(6, round(12 * increment_mm)) if single_increment else 150
    if hold_force_n:
        # At .06 mm/tick the loaded arm still advances while the base catches up.
        last_tick = max(last_tick, int(np.ceil(limit_m/.00006)) + 30)
    if fixed_press:
        press_step_m = state["linear_step_limit_m"] * PRESS_SPEED_FRACTION
        if not np.isfinite(press_step_m) or press_step_m <= 0:
            raise ValueError("press step must be finite and positive")
        limit_m = FIXED_PRESS_M
        last_tick = max(last_tick, int(np.ceil(FIXED_PRESS_M / press_step_m)) + 30)
    reason = "increment elapsed" if single_increment else "approach timed out"
    if turn_return:
        from cookkit import Rotation, turn, _arm_row, planar
        initial_arm_pose = np.linalg.solve(planar(*base), flange)
    target = base.copy()
    approach_goal = flange.copy()
    arm_extension_m = None
    turn_start = None
    press_at_turn = None
    drift_at_stop = None
    max_angle = angle = 0.
    torque_change_nm = None
    cmd = 0.
    hold_ticks = 0
    returning = False
    for_turn_ticks = 0
    progress_error_deg = float("inf")
    progress_tick = 0
    advance = 0.
    arm_press_m = base_press_m = 0.
    turn_press_trim_m = 0.
    base_assist_m = 0.
    entry_advance = None
    unsettled_ticks = stable_ticks = 0
    inward_n = None
    tracking_limited_ticks = 0
    joint_tracking = None
    try:
        for tick in range(last_tick + (2 * turn_leg_ticks + 30 if turn_return else 0) + 1):
            if not 0 <= state.get("state_age_s", float("inf")) <= .15:
                reason = "stale feedback"
                break
            wrench = np.asarray(state.get("ee_wrench_odom"), dtype=float)
            pose = np.asarray(state["base_pose_odom"], dtype=float)
            wrist = np.asarray(state["flange_pose_odom"], dtype=float)
            if (wrench.ndim != 1 or wrench.size < 3 or not np.isfinite(wrench[:3]).all()
                    or not np.isfinite(pose).all() or not np.isfinite(wrist).all()):
                reason = "invalid feedback"
                break
            if not state.get("gripper_closed_cmd") or not .005 < state["gripper_width_m"] < .035:
                reason = "grip unconfirmed"
                break
            force = wrench[:3]
            if tick == 0:
                baseline = force.copy()
            delta = force - baseline
            peak_n = max(peak_n, float(np.linalg.norm(force)), float(np.linalg.norm(delta)))
            shear = max(np.linalg.norm(f - (f @ axis)*axis) for f in (force, delta))
            xy = pose[:2] - base[:2]
            base_m = float(xy @ direction)
            wrist_delta = wrist[:3, 3] - flange[:3, 3]
            wrist_m = float(wrist_delta @ axis)
            if peak_n >= force_limit_n:
                reason = "force limit"
                break
            if shear >= 20:
                reason = "sideways force limit"
                break
            if contact_probe and (-(delta @ axis) >= 5 or -(force @ axis) >= 8):
                reason = "axial load detected"
                break
            if np.linalg.norm(wrist_delta) >= wrist_travel_limit_m:
                reason = "wrist travel limit"
                break
            if np.linalg.norm(xy - base_m*direction) > .003 or abs(pose[2]-base[2]) > .02 or base_m < -.002:
                reason = "base deviated from approach"
                break
            if turn_return:
                # Express both measurements in the arm mount frame, including base yaw.
                arm_position = np.linalg.solve(planar(*pose), wrist[:, 3])[:3]
                arm_extension_m = float((arm_position - initial_arm_pose[:3, 3]) @ initial_arm_pose[:3, 2])
            press_ready = wrist_m >= TURN_ENTRY_TRAVEL_M and -(force @ axis) >= TURN_ENTRY_INWARD_N
            force_ready = True
            if fixed_press:
                arm_press_m = base_press_m = min(FIXED_PRESS_M, (tick+1)*press_step_m)
                inward_n = float(-(force @ axis))
                if setting_delta is not None and turn_start is not None and hold_force_n:
                    error_n = hold_force_n - inward_n
                    if abs(error_n) > 3.:
                        step = min(.00012, press_step_m)
                        adjustment = np.clip(.00001 * error_n, -step, step)
                        turn_press_trim_m = float(np.clip(turn_press_trim_m + adjustment, 0., MAX_TURN_PRESS_TRIM_M))
                    arm_press_m += turn_press_trim_m
                advance = arm_press_m + base_press_m
                target[:2] = base[:2] + base_press_m*direction
                # The arm offset lives in the moving base frame. Convert it to
                # odometry each tick even while holding the same extension.
                arm_tip = initial_arm_pose[:, 3].copy()
                arm_tip[:3] += arm_press_m * initial_arm_pose[:3, 2]
                approach_goal[:3, 3] = (planar(*pose) @ arm_tip)[:3]
                wrist_goal_m = float((approach_goal[:3, 3]-flange[:3, 3]) @ axis)
                press_ready = ((press_ready and (setting_delta is not None or inward_n >= hold_force_n)) or
                               (inward_n > 30. and wrist_m >= .010))
                ready = base_press_m == FIXED_PRESS_M and press_ready
                stable_ticks = stable_ticks + 1 if ready else 0
                force_ready = stable_ticks >= 3
            elif hold_force_n:
                inward_n = float(-(force @ axis))
                error_n = hold_force_n - inward_n
                depth_short = wrist_m < TURN_ENTRY_TRAVEL_M
                stable_ticks = stable_ticks + 1 if press_ready and abs(error_n) <= 3 else 0
                force_ready = stable_ticks >= 3
                # One axial command from first approach through return. Limit outstanding
                # travel when tracking lags, without snapping back to the measured pose.
                step_m = 0.
                if abs(error_n) > 3:
                    step_m = float(np.clip(error_n * .00001, -.00012, .00012))
                elif depth_short:
                    step_m = min(.00012, TURN_ENTRY_TRAVEL_M-wrist_m, (error_n+3) * .00001)
                elif inward_n < TURN_ENTRY_INWARD_N:
                    step_m = min(.00012, (error_n+3) * .00001)
                if step_m > 0:
                    step_m = min(step_m, limit_m - advance)
                    # The arm is position controlled: some command error is needed
                    # to develop contact force. Build it slowly while monitoring load.
                    arm_lag = arm_press_m - arm_extension_m
                    arm_room = max(0., .008 - arm_lag)
                    arm_share = .5 if arm_lag >= .002 else .8
                    arm_step = min(arm_share * step_m, arm_room)
                    base_room = max(0., base_m + .002 - base_press_m)
                    base_step = min(.2 * step_m + min(.00004, .8 * step_m - arm_step), base_room)
                    if arm_step + base_step < .000005 and step_m >= .00006 and not press_ready:
                        tracking_limited_ticks += 1
                    else:
                        tracking_limited_ticks = 0
                    if tracking_limited_ticks >= 30:
                        reason = "press stalled at arm and base tracking bounds"
                        if state.get("arm_q_cmd") is not None and state.get("arm_q") is not None:
                            joint_tracking = {"command_rad": state["arm_q_cmd"], "measured_rad": state["arm_q"]}
                        break
                    arm_press_m += arm_step
                    base_press_m += base_step
                elif step_m < 0 and advance > 0:
                    scale = max(0., advance + step_m) / advance
                    arm_press_m *= scale
                    base_press_m *= scale
                advance = arm_press_m + base_press_m
                base_assist_m = max(0., base_press_m - .2 * advance)
                # Whole-body IK resolves the wrist goal against the measured base.
                # Carry the arm's extension target forward as the base actually moves.
                wrist_goal_m = min(limit_m, base_m + arm_press_m)
                approach_goal[:3, 3] = flange[:3, 3] + wrist_goal_m * axis
                target[:2] = base[:2] + base_press_m * direction
            if turn_return and turn_start is None and press_ready and force_ready:
                press_at_turn = {"base_m": base_m, "wrist_m": wrist_m, "inward_n": float(-(force @ axis)),
                                 "arm_extension_m": arm_extension_m, "press_ticks": tick}
                turn_start = wrist.copy()
                start_torque = wrench[3:6].copy()
                entry_advance = advance
            if turn_start is not None:
                if wrench.size < 6 or not np.isfinite(wrench[3:6]).all():
                    reason = "torque feedback unavailable"
                    break
                rotation = Rotation.from_matrix(wrist[:3,:3] @ turn_start[:3,:3].T)
                # Unwrap the signed twist about the spindle so a small overshoot
                # past 180 degrees is measured continuously through the return.
                quat = rotation.as_quat()
                twist = np.degrees(2 * np.arctan2(quat[:3] @ axis, quat[3]))
                angle += float((twist - angle + 180) % 360 - 180)
                max_angle = max(sign * angle, max_angle)
                torque_change_nm = float((wrench[3:6]-start_torque) @ axis)
                if abs(torque_change_nm) >= 2:
                    reason = "spindle torque change reached 2 Nm"
                    break
                drift = wrist[:3, 3] - turn_start[:3, 3]
                axial_drift = float(drift @ axis)
                drift_exceeded = np.linalg.norm(drift) > .025
                if axial_drift < 0:
                    # Backward relaxation has its own limit; lost press depth ends the outward turn below.
                    drift_exceeded = -axial_drift > .025 or np.linalg.norm(drift - axial_drift*axis) > .025
                base_limit_exceeded = bool(base_m > limit_m + .005)
                if base_limit_exceeded or drift_exceeded:
                    drift_at_stop = {"axial_mm": float(1000 * axial_drift),
                                     "sideways_mm": float(1000 * np.linalg.norm(drift-axial_drift*axis)),
                                     "base_limit_exceeded": base_limit_exceeded,
                                     "inward_n": float(-(force @ axis))}
                    reason = "turn position drift"
                    break
                if abs(angle) > turn_angle_deg + 2:
                    reason = "turn angle outside trial"
                    break
                if not (hold_force_n or fixed_press) and hold_ticks == 8 and for_turn_ticks == 0 and not returning and wrist_m < TURN_ENTRY_TRAVEL_M:
                    reason = f"forward wrist travel fell below {1000 * TURN_ENTRY_TRAVEL_M:g} mm during hold"
                    break
                if hold_ticks == 8 and switch_test and force_ready:
                    reason = "zero-angle hold complete"
                    break
                if (not (hold_force_n or fixed_press) and not returning and for_turn_ticks > 0 and wrist_m < TURN_ENTRY_TRAVEL_M
                        and rotation.magnitude() < np.deg2rad(.7)):
                    reason = "press depth lost at starting orientation"
                    break
                if setting_delta is not None:
                    if abs(angle - setting_delta) <= .5 and force_ready:
                        reason = "setting angle reached"
                        break
                    if cmd >= turn_angle_deg:
                        error_deg = abs(angle - setting_delta)
                        if progress_error_deg - error_deg >= TURN_PROGRESS_DEG:
                            progress_error_deg = error_deg
                            progress_tick = tick
                        elif tick - progress_tick >= TURN_STALL_TICKS:
                            reason = "setting turn stalled"
                            break
                if setting_delta is None and not returning and (angle >= turn_angle_deg - .5 or for_turn_ticks >= turn_leg_ticks or (not (hold_force_n or fixed_press) and (-(force @ axis) < 8
                                      or (for_turn_ticks > 0 and wrist_m < TURN_ENTRY_TRAVEL_M)))):
                    returning = True
                    for_turn_ticks = 0
                    return_from = max(0., angle)
                if returning and ((force_ready and rotation.magnitude() < np.deg2rad(.7)) or for_turn_ticks >= turn_leg_ticks):
                    reason = "return orientation reached" if rotation.magnitude() < np.deg2rad(.7) else "return stalled"
                    break
                if hold_force_n or fixed_press:
                    if inward_n < 8:
                        reason = "contact lost during force hold"
                        break
                    unsettled_ticks = 0 if force_ready else unsettled_ticks + 1
                    if unsettled_ticks >= 30:
                        reason = "axial force did not settle"
                        if setting_delta is None or not fixed_press:
                            break
                        # Cancel the outstanding rotation before waiting for a decision.
                        # Freeze measured orientation and preserve the last issued press.
                        # Do not add more travel while waiting for review.
                        hold_pose = goal.copy()
                        hold_pose[:3, :3] = wrist[:3, :3]
                        hold = _arm_row(np.eye(4), hold_pose, 1) + target.tolist()
                        held = robot.act([hold])
                        if not held["steps"] or not held["steps"][-1]["ik_ok"]:
                            reason = "could not hold pose for press review"
                            break
                        decision = robot.request_review(
                            f"Inward force is {inward_n:.1f} N. Wrist turned {angle:+.1f}° "
                            f"of {setting_delta:+g}°. Inspect the knob and grasp. Retry re-applies "
                            "the original press targets, then continues the turn. Return ends with the hand closed.",
                            ["retry", "return"], cameras=("wrist", "pole"))
                        if decision["action"] != "retry":
                            break
                        cmd = float(np.clip(sign * angle, 0., turn_angle_deg))
                        for_turn_ticks = cmd / turn_step_deg
                        stable_ticks = unsettled_ticks = 0
                        progress_tick = tick
                        progress_error_deg = float("inf")
                        state = robot.proprio()
                        continue
                if force_ready and switch_test and hold_ticks < 8:
                    hold_ticks += 1
                    cmd = 0.
                elif force_ready:
                    for_turn_ticks += 1
                    cmd = max(0., return_from - turn_step_deg*for_turn_ticks) if returning else min(turn_angle_deg, turn_step_deg*for_turn_ticks)
                goal = approach_goal.copy()
                goal[:3,:3] = turn(axis, np.deg2rad(sign * cmd)) @ approach_goal[:3,:3]
                row = _arm_row(np.eye(4), goal, 1) + target.tolist()
                result = robot.act([row])
                if not result["steps"] or not result["steps"][-1]["ik_ok"]:
                    reason = "turn inverse kinematics stopped"
                    break
                state = result["proprio"]
                continue
            if (not fixed_press and base_m >= limit_m) or (fixed_press and base_m > limit_m + .001):
                reason = "base travel limit"
                break
            if tick == last_tick:
                if fixed_press:
                    if wrist_m < TURN_ENTRY_TRAVEL_M:
                        reason = "press timed out below turn-entry travel"
                    elif not press_ready:
                        reason = "press timed out below turn-entry force"
                    else:
                        reason = "press timed out before three consecutive ready readings"
                break
            if not (hold_force_n or fixed_press):
                advance = limit_m if single_increment else min(limit_m, base_m+.0005, (tick+1)*.00025)
                if single_increment and increment_mm > 5:
                    # Ramp from the starting pose; position error does not stall the ramp.
                    advance = min(advance, (tick+1) * .0002)
                target = base.copy()
                # Bias the approach toward arm extension. A 20 mm combined command
                # gives the base 4 mm and the arm the other 16 mm under ideal tracking.
                base_advance = advance * .2 if turn_return else advance
                target[:2] += base_advance * direction
            if turn_return:
                # The flange target is in odometry: it already includes the base contribution.
                if not (hold_force_n or fixed_press):
                    approach_goal = flange.copy()
                    approach_goal[:3, 3] += advance * axis
                row = _arm_row(np.eye(4), approach_goal, 1) + target.tolist()
                result = robot.act([row])
                if not result["steps"] or not result["steps"][-1]["ik_ok"]:
                    reason = "press inverse kinematics stopped"
                    break
                state = result["proprio"]
            else:
                state = robot.act_base([target.tolist()])["proprio"]
        else:
            if setting_delta is not None and turn_start is not None:
                reason = "setting turn time limit"
    finally:
        if reason != "setting angle reached":
            robot.halt_motion()
    return {"ok": reason == "setting angle reached", "needs_review": reason != "setting angle reached", "reason": reason, "base_advance_m": base_m,
            "hold_force_target_n": hold_force_n, "last_hold_inward_n": inward_n, "press_command_m": wrist_goal_m if inward_n is not None else advance,
            "combined_travel_goal_m": increment_mm/1000 if fixed_press else None,
            "joint_tracking_at_stop": joint_tracking, "arm_extension_command_m": arm_press_m, "base_press_command_m": base_press_m, "base_assist_m": base_assist_m,
            "force_offset_m": turn_press_trim_m if fixed_press else (advance-entry_advance if hold_force_n and entry_advance is not None else 0.),
            "press_at_turn": press_at_turn, "drift_at_stop": drift_at_stop, "rotation_started": for_turn_ticks > 0 or max_angle > 1., "zero_angle_ticks": hold_ticks, "target_angle_deg": turn_angle_deg, "max_angle_deg": max_angle, "last_angle_deg": angle,
            "last_commanded_angle_deg": sign * cmd, "spindle_torque_change_nm": torque_change_nm,
            "arm_extension_m": arm_extension_m, "wrist_advance_m": wrist_m, "peak_force_n": peak_n, "knob_depression_confirmed": False}
