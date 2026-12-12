"""Pour the cup the hand holds (side grasp, grasp_cup/v1) into a container: find the container's rim, bring the cup's
lip over its centre, tip the cup by turning the wrist about the hand's approach axis (the lip stays where it is, the
cup swings about it), hold, shake or tap as the ingredient needs, and tip it back upright.

One skill, settings per ingredient (`variant`):
  liquid     (olive oil)                     slow tilt to 100 deg, hold
  thick      (crushed tomatoes)              tilt to 135 deg, hold, two shakes
  sticky     (minced garlic)                 tilt to 135 deg, hold, two taps down
  small_dry  (chili flakes, parmesan)        tilt to 115 deg, three small shakes, over the centre
  chunky     (shrimp, dry pasta, basil)      fast tip to 140 deg, hold
Any setting can be overridden (angle_deg, tilt_s, hold_s, shakes, taps).

Arm only: the agent parks the base with the container in reach first.
"""

import numpy as np

import cookkit as K

VARIANTS = {
    "liquid": {"angle_deg": 100, "tilt_s": 4.0, "hold_s": 3.0, "shakes": 0, "taps": 0, "above_m": 0.05},
    "thick": {"angle_deg": 135, "tilt_s": 2.5, "hold_s": 2.0, "shakes": 2, "taps": 0, "above_m": 0.05},
    "sticky": {"angle_deg": 135, "tilt_s": 2.5, "hold_s": 1.5, "shakes": 0, "taps": 2, "above_m": 0.06},
    "small_dry": {"angle_deg": 115, "tilt_s": 2.0, "hold_s": 1.0, "shakes": 3, "taps": 0, "above_m": 0.06},
    "chunky": {"angle_deg": 140, "tilt_s": 1.2, "hold_s": 1.5, "shakes": 1, "taps": 0, "above_m": 0.06},
}
SHAKE_M = 0.015  # a shake: the cup moved this far each way, across the pour
TAP_M = 0.015  # a tap: down and back up this far
CARRY_CLEAR_M = 0.10  # carried over the container with its bottom this far above the rim


def lip_offset(cup, up, side):
    """From the grasp point to the cup's lip (the rim on the pour side), upright."""
    return cup["grasp_below_top_m"] * up + cup["radius"] * side


def lip_height(theta, cup, rim_top, above_m):
    """Where the lip is held at tilt theta: above_m over the rim, but high enough that the cup's lowest point (its
    bottom's edge on the lip side, cup height x cos(theta) under the lip) clears the rim by 1 cm: upright, the whole
    cup is over the rim; tipped past ~60 deg the lip comes down to above_m."""
    return rim_top + max(above_m, cup["height"] * np.cos(min(abs(theta), np.pi / 2)) + 0.01)


def pour_pose(R0, axis, theta, xy, cup, up, side, rim_top, above_m):
    """The flange pose with the cup turned by theta about the hand's approach axis and its lip over xy."""
    Rt = K.turn(axis, theta)
    S = np.array([xy[0], xy[1], lip_height(theta, cup, rim_top, above_m)])
    G = S - Rt @ lip_offset(cup, up, side)
    return K.flange_for(Rt @ R0, G)


def run(robot, target="pan", variant="liquid", cup_radius_m=0.035, cup_height_m=0.09, grasp_below_top_m=-1.0,
        tilt="left", angle_deg=-1.0, tilt_s=-1.0, hold_s=-1.0, shakes=-1, taps=-1, checked=False, held_width_m=None):
    variant = str(variant).lower()
    if variant not in VARIANTS:
        return {"ok": False, "reason": f"variant must be one of {sorted(VARIANTS)}"}
    s = dict(VARIANTS[variant])
    for k, v in (("angle_deg", angle_deg), ("tilt_s", tilt_s), ("hold_s", hold_s), ("shakes", shakes), ("taps", taps)):
        if v is not None and float(v) >= 0:  # (negative: the variant's)
            s[k] = v
    cup = {"radius": float(cup_radius_m), "height": float(cup_height_m),
           "grasp_below_top_m": float(grasp_below_top_m) if float(grasp_below_top_m) >= 0 else float(cup_height_m) / 2}
    p = robot.proprio()
    if held_width_m is None:
        held_width_m = p["gripper_width_m"]

    def secure(state):
        status = state.get("gripper_status") or {}
        return (state["gripper_closed_cmd"] and status.get("result") == "held"
                and not status.get("busy", True)
                and abs(state["gripper_width_m"] - held_width_m) < .004)

    def follow_loaded(path):
        # Keep telemetry checks close together as the load shifts across the pads.
        for chunk in np.array_split(path, max(1, int(np.ceil(len(path) / 5)))):
            state = K.follow(robot, chunk, 1)
            if not secure(state):
                return "can grip changed"
            if not state["reached"]:
                return "waypoint not reached"
        return None

    if checked and not secure(p):
        return {"ok": False, "reason": "can grip changed before carry"}
    if p["gripper_width_m"] < K.EMPTY_W:
        return {"ok": False, "reason": "the hand holds nothing"}
    F0 = K.flange(robot)
    R0 = F0[:3, :3]
    axis = R0[:, 2]
    if abs(axis[2]) > 0.3:
        return {"ok": False, "reason": "the cup is not held from the side (the hand is not level): grasp it with grasp_cup"}
    axis = K.unit([axis[0], axis[1], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    # tipping toward the robot's left or right: the lip on that side, the cup turned about the approach axis toward it
    left = np.cross(up, axis)  # the robot's left as the hand points
    side = left if str(tilt).lower() == "left" else -left
    sign = 1.0 if np.dot(np.cross(axis, up), side) > 0 else -1.0  # +theta about `axis` tips `up` toward cross(axis, up)

    rim = K.find_container(robot, target, tag="target")
    if rim is None:
        return {"ok": False, "reason": f"no {target!r} found by the wrist or pole camera"}
    if checked and rim["radius"] < cup["radius"] + .035:
        return {"ok": False, "reason": "detected saucepan too narrow for can pour", "target": rim}
    c = np.array(rim["center"])
    xy, top, above = c[:2], rim["top"], float(s["above_m"])  # the lip over the centre

    # carry: up, across, down to the upright start (the cup's bottom CARRY_CLEAR_M over the rim while crossing)
    start = pour_pose(R0, axis, 0.0, xy, cup, up, side, top, above)
    carry_z = rim["top"] + CARRY_CLEAR_M + (cup["height"] - cup["grasp_below_top_m"]) - K.PADS * axis[2]
    here = K.flange(robot)
    here[2, 3] = max(here[2, 3], carry_z)
    p = K.move(robot, here, 1, label="carry_up")
    if checked and not (p["reached"] and secure(p)):
        return {"ok": False, "reason": "carry height not reached"}
    over = start.copy()
    over[2, 3] = max(over[2, 3], carry_z)
    p = K.move(robot, over, 1, label="carry_over")
    if checked and not (p["reached"] and secure(p)):
        return {"ok": False, "reason": "over-pan carry incomplete"}
    p = K.move(robot, start, 1, label="pour_start")
    if checked and not secure(p):
        return {"ok": False, "reason": "can grip changed before tilt"}
    if not p["reached"]:
        return {"ok": False, "reason": "could not hold the cup over the container: out of reach from here", "target": rim}
    K.look(robot, ("wrist", "pole"), tag="before_pour")

    th = np.deg2rad(float(s["angle_deg"]))
    n = max(3, int(float(s["tilt_s"]) * K.HZ))
    tilt_path = [pour_pose(R0, axis, sign * th * t, xy, cup, up, side, top, above) for t in np.linspace(0, 1, n)[1:]]
    if checked:
        failure = follow_loaded(tilt_path)
        if failure:
            return {"ok": False, "reason": failure + " during tilt"}
    else:
        K.follow(robot, tilt_path, 1)
    tipped = K.flange(robot)
    K.look(robot, ("wrist", "pole"), tag="pouring")
    K.hold(robot, float(s["hold_s"]) / 2, 1)
    for k in range(int(s["shakes"])):  # across the pour and back, quickly
        a = tipped.copy()
        a[:3, 3] += SHAKE_M * side
        b = tipped.copy()
        b[:3, 3] -= SHAKE_M * side
        K.follow(robot, [a, a, b, b, tipped], 1, settle=False)
    for k in range(int(s["taps"])):
        d = tipped.copy()
        d[2, 3] -= TAP_M
        K.follow(robot, [d, d, tipped, tipped], 1, settle=False)
    K.hold(robot, float(s["hold_s"]) / 2, 1)
    if checked and not secure(robot.proprio()):
        return {"ok": False, "reason": "can grip changed at full tilt"}
    K.look(robot, ("wrist", "pole"), tag="poured")
    back = [pour_pose(R0, axis, sign * th * t, xy, cup, up, side, top, above) for t in np.linspace(1, 0, max(3, n // 2))[1:]]
    if checked:
        failure = follow_loaded(back)
        if failure:
            return {"ok": False, "reason": failure + " during upright return"}
    else:
        K.follow(robot, back, 1)
    away = K.flange(robot)
    away[2, 3] = max(away[2, 3], carry_z)
    p = K.move(robot, away, 1, label="lift_away")
    if checked and not (p["reached"] and secure(p)):
        return {"ok": False, "reason": "lift away incomplete"}
    return {"ok": True, "reason": f"poured ({variant}) into the {target}", "variant": variant, "settings": s,
            "target": {k: rim[k] for k in ("center", "radius", "top", "camera")}}
