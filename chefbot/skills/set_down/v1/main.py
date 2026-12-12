"""Set down what the hand holds (an ingredient cup, held from the side): over the spot, lower it until it touches
(the arm's force estimate, or the arm held back), let go, back the hand out the way it came in, and lift it clear.

The spot: `where` = "back" (where it was picked up: grasp_cup's spot_forward_m, spot_left_m, from the robot as it
stands; the base must not have moved since), "here" (under the hand, moved by forward_m, right_m if given), or
something to put it on (e.g. "tray"): its middle. The surface's height comes from the depth around the spot.

Arm only: the agent parks the base with the spot in reach first.
"""

import numpy as np

import cookkit as K
from image_point import placement_center

CLEAR_M = 0.03  # lowered quickly to this far above the surface, then slowly until it touches
TOUCH_N = 5.0


def run(robot, where="back", spot_forward_m=0.0, spot_left_m=0.0, forward_m=0.0, right_m=0.0, grasp_above_bottom_m=0.045,
        radius_m=0.035, tag="", surface_z_m=None):
    p = robot.proprio()
    bowl = str(where).lower() == "counter" and str(tag) == "fridge_bowl"
    image_mode = str(where).lower() == "image"
    rim_held = bowl or image_mode
    if rim_held:
        if not p["gripper_closed_cmd"] or (p.get("gripper_status") or {}).get("busy"):
            return {"ok": False, "reason": "stationary grasp required"}
    elif p["gripper_width_m"] < K.EMPTY_W:
        return {"ok": False, "reason": "the hand holds nothing"}
    F = K.flange(robot)
    R = F[:3, :3]
    held = F[:3, 3] + K.PADS * R[:, 2]  # the grasp point
    base_yaw = robot.proprio()["base_pose_odom"][2]
    fwd = np.array([np.cos(base_yaw), np.sin(base_yaw), 0.0])
    left = np.array([-fwd[1], fwd[0], 0.0])
    obs = None if image_mode else K.look(robot, tag="setdown")
    where = str(where).lower()
    if image_mode:
        question = "Select the center of a clear counter patch wide enough for the held bowl."
        for _ in range(3):
            reply = robot.request_review(question, ["point", "return"], cameras=("pole", "wrist"))
            if reply["action"] == "return":
                return {"ok": False, "reason": "selection ended; holding"}
            obs = robot.observe(["pole", "wrist"])
            center = placement_center(reply, obs["cameras"], held[2], float(radius_m),
                                      None if surface_z_m is None else float(surface_z_m))
            if center is not None:
                break
            question = "The selected patch has insufficient flat depth coverage or an obstruction. Pick another patch."
        else:
            return {"ok": False, "reason": "no supported placement point; holding"}
        surface = float(center[2])
        spot = np.r_[center[:2] - float(radius_m) * K.unit(R[:2, 2]), held[2]]
        robot.log("placement", reply["camera"], reply["pixel"], center.tolist())
    elif bowl:
        if not robot.request_review("Confirm the bowl is held and the counter patch ahead of the hand is clear.",
                                    ["approve", "return"], cameras=("pole", "wrist"))["action"] == "approve":
            return {"ok": False, "reason": "counter placement declined; holding"}
        xy = np.asarray(p["base_pose_odom"][:2]) + float(spot_forward_m) * fwd[:2] + float(spot_left_m) * left[:2]
        surface = K.surface_below(robot, xy, obs, radius_m=.10)
        spot = np.r_[xy - float(radius_m) * K.unit(R[:2, 2]), held[2]]
        robot.log("bowl placement center and surface", xy.tolist(), surface)
    elif where == "back":
        if float(spot_forward_m) == 0.0 and float(spot_left_m) == 0.0:
            return {"ok": False, "reason": "where=back needs spot_forward_m and spot_left_m (grasp_cup returns them)"}
        bx, by, _ = robot.proprio()["base_pose_odom"]
        spot = np.array([bx, by, 0.0]) + float(spot_forward_m) * fwd + float(spot_left_m) * left
        spot = spot + float(forward_m) * fwd - float(right_m) * left
        spot[2] = held[2]
        surface = K.surface_below(robot, spot[:2], obs, radius_m=float(radius_m) + 0.10, exclude_r=float(radius_m) + 0.015)
    elif where in ("here", ""):
        spot = held + float(forward_m) * fwd - float(right_m) * left
        surface = K.surface_below(robot, spot[:2], obs)
    else:
        found = K.find(robot, where, obs)
        if not found:
            return {"ok": False, "reason": f"no {where!r} found by the wrist or pole camera"}
        spot = found[0]["center"].copy()
        surface = found[0]["top"]
        spot = spot + float(forward_m) * fwd - float(right_m) * left
    if surface is None:
        return {"ok": False, "reason": "no flat surface seen there", "spot": np.round(spot, 4).tolist()}
    above = surface + float(grasp_above_bottom_m) + CLEAR_M  # the grasp point's height with the bottom CLEAR_M up
    carry = K.flange(robot)
    carry[2, 3] = max(carry[2, 3], above - K.PADS * R[2, 2] + 0.05)
    if not K.move(robot, carry, 1, label="carry_up")["reached"] and rim_held:
        return {"ok": False, "reason": "carry height incomplete; holding"}
    over = K.flange_for(R, [spot[0], spot[1], max(above, held[2])])
    over[2, 3] = max(over[2, 3], carry[2, 3])
    p = K.move(robot, over, 1, label="over")
    if rim_held and not p["reached"]:
        return {"ok": False, "reason": "counter approach incomplete; holding"}
    p = K.move(robot, K.flange_for(R, [spot[0], spot[1], above]), 1, label="down")
    if not p["reached"]:
        return {"ok": False, "reason": "could not reach the spot: out of reach from here", "spot": np.round(spot, 4).tolist()}
    p, travelled, how = K.press_along(robot, [0, 0, -1], CLEAR_M + 0.03, TOUCH_N, step_m=0.002, g=1, label="touch")
    pad_z = K.flange(robot)[2, 3] + K.PADS * R[2, 2]
    supported = how == "force" and abs(pad_z - float(grasp_above_bottom_m) - surface) <= .012
    if rim_held and not supported:
        choice = robot.request_review("Verify the bowl bottom is resting flat on the counter before opening. "
                                      "Return holds in place.", ["approve", "return"], cameras=("wrist", "pole"))
        if choice["action"] != "approve":
            return {"ok": False, "reason": "support unconfirmed; holding", "surface_z": surface}
    elif how == "travel":
        robot.log("set_down: never touched; letting go", round(travelled, 3), "m lower anyway")
    opened = K.open_hand(robot)
    if rim_held:
        for _ in range(15):
            if opened["gripper_width_m"] >= .06 and not (opened.get("gripper_status") or {}).get("busy"):
                break
            opened = K.hold(robot, .15, g=0.)
        else:
            return {"ok": False, "reason": "opening unconfirmed; arm stationary"}
    out = K.flange(robot)
    out[:3, 3] -= 0.10 * R[:, 2]  # back out along the approach
    K.move(robot, out, 0, label="back_out")
    K.lift(robot, 0.06, 0, label="clear")
    K.look(robot, ("wrist", "pole"), tag="set")
    return {"ok": True, "reason": "set down" + ("" if how != "travel" else " (it never pushed back: check it stands)"),
            "touched_by": how, "spot": [round(float(v), 4) for v in spot], "surface_z": round(float(surface), 4)}
