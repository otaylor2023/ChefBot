"""Retrieve an upright bowl from an open shelf by its front rim."""
import cv2
import numpy as np
import cookkit as K


def locate(robot, query):
    obs = K.look(robot, tag="fridge_shelf")
    for obj in K.find(robot, query, obs, all_candidates=True):
        rim = K.container_geometry(obj)
        if not .035 <= rim["radius"] <= .16:
            continue
        frame = obj["cam"]["rgb"].copy()
        x0, y0, x1, y1 = map(int, obj["box"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        robot.save_image("selected_bowl_" + obj["camera"], frame)
        center = np.array(rim["center"])
        direction = K.unit(np.r_[center[:2] - np.asarray(obs["proprio"]["base_pose_odom"][:2]), 0.])
        lateral = np.cross([0., 0., 1.], direction)
        delta = obj["points"] - center
        near = (abs(delta @ lateral) < .022) & (delta[:, 2] > -.016) & (delta @ direction < -.4 * rim["radius"])
        if near.sum() >= 12:
            stripe = obj["points"][near]
            edge = np.percentile((stripe - center) @ direction, 12)
            rim["front"] = (center + edge * direction).tolist()
        robot.log("bowl", rim)
        return obs, rim
    return obs, None


def confirmed(robot, question):
    return robot.request_review(question, ["approve", "return"], cameras=("wrist", "pole"))["action"] == "approve"


def gripping(p):
    st = p.get("gripper_status") or {}
    return st.get("busy") is False and st.get("result") == "held" and .003 < p["gripper_width_m"] < .036


def thin_rim(p):
    status = p.get("gripper_status") or {}
    return (p["gripper_closed_cmd"] and status.get("busy") is False and status.get("result") in ("held", "empty")
            and 0 < p["gripper_width_m"] < .004)


def verify_thin_rim(robot, inward, for_counter=False):
    if not thin_rim(robot.proprio()):
        return {"ok": False, "reason": "thin-rim grasp unavailable; stationary"}
    if not confirmed(robot, "Inspect both fingers and the supported rim. Approve a 15 mm test lift with the "
                     "current grip to see whether the bowl follows. Return holds in place."):
        return {"ok": False, "reason": "grasp review ended in place"}
    rest = K.flange(robot)
    lifted = rest.copy()
    lifted[2, 3] += .015
    if not K.move(robot, lifted, g=1., label="thin rim test lift")["reached"]:
        return {"ok": False, "reason": "test lift incomplete; stationary"}
    if not confirmed(robot, "Compare the pole and wrist frames before and after the lift. Did the entire bowl "
                     "follow the hand and clear the shelf, with the withdrawal path clear?"):
        return {"ok": False, "reason": "test lift unconfirmed; stationary"}
    return finish_withdrawal(robot, inward, thin_verified=True, for_counter=for_counter)


def open_for_rim(robot):
    p = K.open_hand(robot, .038)
    for _ in range(25):
        if abs(p["gripper_width_m"] - .038) <= .003 and not (p.get("gripper_status") or {}).get("busy"):
            return True
        p = K.hold(robot, .2, g=0.)
    return False


def retrieve(robot, bowl, query, for_counter=False):
    p = robot.proprio()
    if p["gripper_closed_cmd"] or p["gripper_width_m"] < .037:
        return {"ok": False, "reason": "start with empty open fingers"}
    base = np.array(p["base_pose_odom"])
    center = np.array(bowl["center"])
    up = np.array([0., 0., 1.])
    inward = K.unit(np.r_[center[:2] - base[:2], 0.])
    front = np.array(bowl.get("front", center - bowl["radius"] * inward)) + .006 * inward
    front[2] -= .008
    pitch = np.deg2rad(55. if np.linalg.norm(front[:2] - base[:2]) < .65 and front[2] < .80 else 25.)
    approach = np.cos(pitch) * inward - np.sin(pitch) * up
    R = K.near_turn(robot, K.hand_frame(approach, inward))
    rest = K.flange_for(R, front)
    entry = rest.copy()
    entry[:3, 3] += -.16 * inward + .035 * up
    lift = rest.copy()
    lift[2, 3] += .025
    radius = np.linalg.norm(front[:2] - base[:2])
    if not .39 < radius < .82:
        return {"ok": False, "reason": "reposition base facing exposed rim", "rim_range_m": float(radius)}
    if not confirmed(robot, f"Check selected_bowl image for {query}. Approve only with the front rim exposed, "
                     "space above for the angled hand, and a clear straight path from shelf to base."):
        return {"ok": False, "reason": "shelf approach declined"}
    if not open_for_rim(robot):
        return {"ok": False, "reason": "pregrasp width not reached"}
    if not K.move(robot, entry, label="outside shelf")["reached"]:
        return {"ok": False, "reason": "entry pose unreachable"}
    above = rest.copy()
    above[2, 3] += .035
    if not K.move(robot, above, label="above exposed rim")["reached"]:
        return {"ok": False, "reason": "rim approach incomplete"}
    for attempt in range(3):
        for adjustment in range(6):
            answer = robot.request_review("Inspect the front rim between the open fingers. Approve to descend 35 mm "
                                          "and close, reposition to adjust odom XY, or return to back out empty.",
                                          ["approve", "reposition", "return"], cameras=("wrist", "pole"))
            if answer["action"] == "approve":
                break
            if answer["action"] == "return" or adjustment == 5:
                K.move(robot, entry, label="back out empty")
                return {"ok": False, "reason": "rim alignment ended"}
            offset = np.array(answer["offset_xy_m"])
            above[:2, 3] += offset
            rest[:2, 3] += offset
            lift[:2, 3] += offset
            if not K.move(robot, above, label="adjust above rim")["reached"]:
                return {"ok": False, "reason": "rim adjustment incomplete"}
        if not K.move(robot, rest, label="straddle rim")["reached"]:
            return {"ok": False, "reason": "rim pose incomplete"}
        robot.gripper_grasp(50., .05)
        for _ in range(30):
            p = K.hold(robot, .2, g=1.)
            if gripping(p) or thin_rim(p):
                p = K.hold(robot, .3, g=1.)
                if gripping(p) or thin_rim(p):
                    break
        if gripping(p):
            break
        if thin_rim(p):
            return verify_thin_rim(robot, inward, for_counter)
        status = p.get("gripper_status") or {}
        if status.get("result") != "empty" or status.get("busy") or attempt == 2:
            confirmed(robot, "Grip unconfirmed. Inspect shelf and hand. Ending in place with the current command.")
            return {"ok": False, "reason": "unconfirmed grip; stationary"}
        answer = robot.request_review("Empty grasp. If the bowl is supported and fingers are clear, retry opens "
                                      "the hand and returns above the rim for alignment.",
                                      ["retry", "return"], cameras=("wrist", "pole"))
        if answer["action"] != "retry":
            return {"ok": False, "reason": "missed rim; stationary"}
        if not open_for_rim(robot) or not K.move(robot, above, label="retry above rim")["reached"]:
            return {"ok": False, "reason": "could not return above rim"}
    if not K.move(robot, lift, g=1., label="test lift")["reached"]:
        return {"ok": False, "reason": "test lift incomplete; holding"}
    if not gripping(robot.proprio()) or not confirmed(robot, "Did only the bowl lift clear of its support? Check "
            "clearance for its full width and rear edge through the shelf opening. Approve to withdraw upright."):
        return {"ok": False, "reason": "withdrawal unconfirmed; holding"}
    return finish_withdrawal(robot, inward, for_counter=for_counter)


def finish_withdrawal(robot, inward, thin_verified=False, for_counter=False):
    def held(p):
        return gripping(p) or (thin_verified and thin_rim(p))

    p = robot.proprio()
    if not held(p):
        return {"ok": False, "reason": "held bowl required"}
    start = K.flange(robot)
    pads = start[:3, 3] + K.PADS * start[:3, 2]
    distance = float(np.dot(pads[:2] - np.array(p["base_pose_odom"][:2]), inward[:2]) - .11)
    carry = start.copy()
    carry[:3, 3] -= max(0., distance) * inward
    for waypoint in K.lerp_poses(start, carry, 1 + max(1, int(np.ceil(distance / .04)))):
        p = K.move(robot, waypoint, g=1., label="withdraw upright")
        if not p["reached"] or not held(p):
            return {"ok": False, "reason": "withdrawal incomplete; holding"}
    message = "Is the entire bowl clear of the shelf and supported in the hand?"
    if for_counter:
        message += " Approve the 4 cm shift toward the center of the doorway for travel."
    clear = confirmed(robot, message)
    if clear and not held(robot.proprio()):
        return {"ok": False, "reason": "grip changed after withdrawal; stationary"}
    if clear and for_counter:
        return center_for_carry(robot, robot.proprio())
    return {"ok": clear, "reason": "bowl retrieved" if clear else "extraction unconfirmed", "holding": held(robot.proprio())}


def center_for_carry(robot, p):
    end = K.flange(robot)
    yaw = p["base_pose_odom"][2]
    end[:2, 3] += .04 * np.array([-np.sin(yaw), np.cos(yaw)])
    result = K.move(robot, end, g=1., label="center bowl for retreat")
    holding = gripping(result) or thin_rim(result)
    return {"ok": result["reached"] and holding, "reason": "carry alignment", "holding": holding}


def run(robot, query="black bowl", stage="retrieve", view_yaw_deg=0.):
    if stage == "tuck_for_shelf":
        p = robot.proprio()
        ready = np.array([0., -1.34, 0., -2.01, 0., 1.62, .785])
        compact = [0., -1.55, 0., -1.95, 0., 1.52, .785]
        if p["gripper_closed_cmd"] or p["gripper_width_m"] < .035 or max(abs(p["arm_q"] - ready)) > .04:
            return {"ok": False, "reason": "start from ready with empty open fingers"}
        for _ in range(12):
            p = robot.act_joints([[*compact, 0.]] * 5)["proprio"]
            if np.max(np.abs(np.asarray(p["arm_q"]) - compact)) < .015:
                return {"ok": True, "reason": "tucked for shelf navigation"}
        return {"ok": False, "reason": "shelf tuck incomplete"}
    if stage == "align_carry":
        p = robot.proprio()
        if not (thin_rim(p) or gripping(p)):
            return {"ok": False, "reason": "carry grip unavailable"}
        if not confirmed(robot, "Confirm the retrieved bowl is in the hand with room to shift it 4 cm "
                         "toward the center of the doorway before reversing."):
            return {"ok": False, "reason": "carry alignment declined"}
        return center_for_carry(robot, p)
    if stage == "verify_rim":
        return verify_thin_rim(robot, K.unit(K.flange(robot)[:3, 2] * [1., 1., 0.]))
    if stage == "finish_withdrawal":
        return finish_withdrawal(robot, K.unit(K.flange(robot)[:3, 2] * [1., 1., 0.]))
    if stage == "retract_empty":
        p = robot.proprio()
        if p["gripper_closed_cmd"] or p["gripper_width_m"] < .035:
            return {"ok": False, "reason": "empty open hand required"}
        start = K.flange(robot)
        end = start.copy()
        outward = -K.unit(start[:3, 2] * [1., 1., 0.])
        end[:3, 3] += .28 * outward
        for waypoint in K.lerp_poses(start, end, 9):
            if not K.move(robot, waypoint, g=0., label="withdraw empty")["reached"]:
                return {"ok": False, "reason": "withdrawal incomplete"}
        return {"ok": True, "reason": "empty hand withdrawn"}
    if stage not in ("retrieve", "retrieve_for_counter", "survey", "look"):
        return {"ok": False, "reason": "unknown stage"}
    if stage in ("retrieve", "retrieve_for_counter", "look"):
        p = robot.proprio()
        if p["gripper_closed_cmd"] or p["gripper_width_m"] < .035:
            return {"ok": False, "reason": "shelf look requires an empty open hand"}
        F = K.flange(robot)
        view = K.view_pose(robot, yaw_deg=view_yaw_deg, pitch_deg=0.)
        view[:3, 3] = F[:3, 3]
        # Locate and review the bowl in the actual frame even when the camera aim stops short.
        K.move(robot, view, label="face shelves")
    _, bowl = locate(robot, query)
    if bowl is None or stage in ("look", "survey"):
        return {"ok": bowl is not None, "bowl": bowl, "stage": "survey"}
    return retrieve(robot, bowl, query, for_counter=stage == "retrieve_for_counter")
