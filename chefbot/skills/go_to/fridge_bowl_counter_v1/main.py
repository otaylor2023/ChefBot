"""Carry the verified upright black bowl from the open refrigerator to the stove-side counter."""
import math
import numpy as np

from chefbot.interface.fr3 import flange
from chefbot.interface.types import Pose2D
from chefbot.interface.workspace import BODY, Footprint
from chefbot.scripts import real_nav as nav
from chefbot.scripts.real_map import load


def carry(env, run_dir, grid, shelf, target, name, approach=0.):
    raw = env.raw_state()
    if not raw.get("arm_live") or (env.gripper_last_command() or {}).get("kind") != "grasp":
        raise RuntimeError("arm readings and an active bowl grasp are required")
    q = raw["arm_q"]
    F = flange(q)
    pad = BODY.to_base([F[:3, 3] + .103 * F[:3, 2]])[0]
    heading = F[:2, 2] / np.linalg.norm(F[:2, 2])
    bowl = np.r_[pad[:2] + .082 * heading, .104]  # near-rim grasp, with 22 mm beyond the estimated radius
    arm_footprint = nav.embodiment().footprint_below(q)

    def footprint(top=math.inf):
        fp = arm_footprint(top)
        return Footprint(fp.rect, np.vstack([fp.discs, bowl])) if top >= pad[2] - .12 else fp

    speed, yaw_speed, _ = nav.base_speeds(nav.embodiment(), "normal", None, None)
    robot = nav.make_robot(env, grid, footprint_below=footprint, speed=speed, yaw_speed=yaw_speed,
                           allow_arm_env=True, tol=.012, margin=.008 if name == "retreat" else .05,
                           arrive_hold=True, turn_in_room=True)
    nav.set_shelf_door_layer(robot, grid, shelf, raw, carried_disc=bowl)
    result = nav.go_planned(env, target, grid, robot=robot, approach_m=approach,
                            log_dir=run_dir / name, confirm=lambda _: None)
    return result


def deliver(env, map_dir, out):
    grid, places = load(map_dir)
    shelf, counter = places["fridge_shelf"], places["counter_north"]
    loc = env.localization()
    if not loc.live or loc.mocap_pose is None:
        return {"ok": False, "reason": "live localization required"}
    p = loc.mocap_pose
    if math.hypot(p.x-shelf["x"], p.y-shelf["y"]) > .025 or abs(nav.wrap(p.yaw-math.radians(shelf["yaw_deg"]))) > .05:
        return {"ok": False, "reason": "start at fridge_shelf after pickup and carry alignment"}
    fine = nav.shelf_docking_grid(map_dir, shelf, resolution=.005, drawer_top=1.)
    result = carry(env, out, fine, shelf, Pose2D(2.995, p.y, p.yaw), "retreat")
    if not result["ok"]:
        return result
    target = Pose2D(counter["x"], counter["y"], math.radians(counter["yaw_deg"]))
    result = carry(env, out, grid, shelf, target, "direct", approach=.22)
    if result["ok"] or result.get("moved") or result.get("status") != "no_path":
        return result
    result = carry(env, out, grid, shelf, Pose2D(2.88, -.95, math.radians(-93)), "aisle")
    if result["ok"]:
        result = carry(env, out, grid, shelf, target, "stove-counter", approach=.22)
    return result


def run(kitchen):
    if kitchen.host.dry_run:
        return {"ok": True, "moved": False, "reason": "dry run"}
    if kitchen.confirm:
        input("Verified bowl held and aisle clear? Enter to carry to the stove-side counter: ")
    kitchen.host.halt()
    try:
        return deliver(kitchen.env, kitchen.map_dir, kitchen.out)
    finally:
        kitchen.host.start_here()
