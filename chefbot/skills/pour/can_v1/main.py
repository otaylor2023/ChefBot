"""Grasp an upright open can and pour its contents into the saucepan."""
import cup_grasp
import cup_pour


def run(robot, can="open food can", pan="saucepan", tilt="left", force_n=50., fits=False):
    if tilt not in ("left", "right") or not 5 <= force_n <= 50:
        return {"ok": False, "reason": "use left or right tilt and a 5–50 N grasp"}
    state = robot.proprio()
    if state["gripper_closed_cmd"] and state["gripper_width_m"] > .004:
        return {"ok": False, "reason": "can pickup needs an empty hand"}
    grasp = cup_grasp.run(robot, cup=can, force_n=force_n, checked=True, fits=bool(fits))
    if not grasp["ok"]:
        return {**grasp, "stage": "pickup"}
    size = grasp["cup"]
    result = cup_pour.run(robot, target=pan, variant="thick", tilt=tilt, cup_radius_m=size["radius"],
                          cup_height_m=size["height"], grasp_below_top_m=size["grasp_below_top_m"],
                          tilt_s=6., shakes=0, checked=True, held_width_m=grasp["width_m"])
    return {**result, "stage": "pour", "pickup": grasp}
