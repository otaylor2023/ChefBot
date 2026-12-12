"""Run a lab skill on the real robot: the same sandboxed episode as in the sims (runtime/episode.py), its host the
robot (environments/real/host.py).

    python -m chefbot.runtime.run_real --skill pick_up/chefbot_v30 --arg object="red cup" [--dry-run] [--yes]

Before: the robot up with the onboard server (onboard/bringup/launch.sh: the arm and base drivers, OpenSai, the
server), and on this computer environments/real/up.sh (the tunnel to the onboard server, environments/real/
config.yaml's url, and the vision server for skills that use it, VISION_URL), the model keys in .env.

--ready first takes the arm to the ready position (interface/workspace.py READY: looking forward and down; --home is the same). --confirm: Enter before each move (the default runs them; Ctrl-C stops). --dry-run: nothing is sent to the arm or the gripper, the arm taken
to be where it was commanded, the cameras real. Arm and base by default (the base guarded by --base-mode: mocap, or
odometry in a house); --arm: the arm only (the base holds); --base: the base only (the arm holds). The episode's files (result.json,
trace.jsonl, calls.jsonl, skill_log.txt, the skill's images) go to runs/real/<skill>__<time>/; nothing scores it.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from chefbot import embodiments, skills
from chefbot.runtime import models as M
from chefbot.runtime.episode import LIMITS, run_episode

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "real"


def _arg(s: str) -> tuple[str, object]:
    k, _, v = s.partition("=")
    try:
        return k, json.loads(v)
    except json.JSONDecodeError:
        return k, v


def skill_stage(manifest, args):
    return args.get("stage", (manifest.get("args") or {}).get("stage", {}).get("default"))


def default_start_place(manifest, args):
    real = manifest.get("real", {})
    route = real.get("stage_start_places", {}).get(skill_stage(manifest, args))
    if route is None:
        return real.get("start_at")
    key = route["arg"]
    selected = args.get(key, manifest["args"][key].get("default"))
    if selected not in route["places"]:
        raise ValueError(f"Unknown {key} {selected!r}; choose from {list(route['places'])}")
    return route["places"][selected]


def main() -> None:
    from chefbot.environments.real.host import FLANGE_Z_MIN, RealHost

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, help="a registered skill, e.g. pick_up/chefbot_v30")
    ap.add_argument("--arg", action="append", default=[], type=_arg, help="a skill argument, name=value (repeatable)")
    ap.add_argument("--robot", default="tidybot_fr3", help="the embodiment the real robot is (default tidybot_fr3)")
    ap.add_argument("--speed", help="arm and base speed profile (defaults to the skill’s real.speed, otherwise slow)")
    ap.add_argument("--arm-speed", help="the arm's speed profile (default --speed)")
    ap.add_argument("--base-speed", help="the base's speed profile (default --speed; refused over the robot's base cap)")
    ap.add_argument("--dry-run", action="store_true", help="send nothing to the arm or the gripper")
    ap.add_argument("--point-window", action="store_true", help="open a local click window for image-point reviews")
    ap.add_argument("--confirm", action="store_true", help="wait for Enter before each move")
    only = ap.add_mutually_exclusive_group()
    only.add_argument("--arm", action="store_true", help="the arm only: the base holds (act's base part is held where the base is)")
    only.add_argument("--base", action="store_true", help="the base only: the arm holds (act moves the base only; act_arm/act_joints refused)")
    ap.add_argument("--base-mode", default="mocap", choices=["mocap", "odometry"],
                    help="how the base is guarded when it moves: mocap (default: stopped whenever mocap is lost; our kitchen) "
                         "or odometry (wheel odometry alone, no faster than the normal profile; a house: no mocap)")
    ap.add_argument("--map", help="a map folder (maps/README.md, e.g. maps/src_kitchen_work): with --base-mode mocap the base is kept "
                    "off its counters and fixtures and no faster than it can stop (a move into one stops the robot)")
    ap.add_argument("--start-at", metavar="PLACE", help="drive the base first to this place of --map's (places.yaml / marked.yaml; "
                    "mark one with python -m chefbot.environments.real.place mark NAME --map DIR), by mocap, within 1 cm / 1 deg")
    ap.add_argument("--keep-arm", action="store_true", help="driving to the start place, the arm keeps its pose (its joints held, "
                    "the hand riding with the base) instead of going to ready first: for an arm close to something ready's path would hit")
    ap.add_argument("--no-start-at", action="store_true", help="don't drive to the skill's start place (its manifest's real.start_at): start where the robot is")
    ap.add_argument("--ready", "--home", dest="ready", action="store_true", help="the arm to the ready position before the skill (--home: the same; always before driving to a start place)")
    ap.add_argument("--flange-z-min", type=float, default=FLANGE_Z_MIN, help="the flange's height floor over the base, arm base frame (m)")
    ap.add_argument("--solver", help="the arm solver (embodiments/arm_solvers: qp, osc, legacy; default the robot's)")
    ap.add_argument("--url", help="the onboard server (default: environments/real/config.yaml's)")
    ap.add_argument("--model-usd", type=float, default=LIMITS["model_usd"], help="the episode's model budget")
    ap.add_argument("--think-s", type=float, default=LIMITS["think_s"])
    ap.add_argument("--steps", type=int, help="override the skill's control-step budget (15 Hz)")
    ap.add_argument("--out", type=Path, help="the episode's folder (default runs/real/<skill>__<time>)")
    ap.add_argument("--evidence", help="the open evidence episode's laptop folder: commands, events and poses go into it "
                                       "(default $CHEFBOT_EVIDENCE_DIR; docs/evidence.md)")
    a = ap.parse_args()
    if a.skill.strip("/") == "ready/v1":
        # On the real robot "ready" is the high ready (interface/workspace.py READY: the robot computer's, the arm
        # folded up over the base), never ready/v1's low ready out in front, which ran into things (2026-12-09): the
        # host's go_ready, then the arm-holding look program. With a start place (the agent's `go`), tucked before the
        # drive and left tucked; with --keep-arm, not moved at all.
        a.skill = str(REPO / "chefbot/realagent/programs/look/realagent")
        if not a.start_at and not a.keep_arm:
            a.ready = True
        print("[run_real] ready: the high ready (the host's), not ready/v1's low one")

    M.load_env(REPO / ".env")
    skill = skills.load(a.skill)
    robot = embodiments.load(a.robot)
    if a.solver:
        robot.kin.solver = a.solver
    robot.kin.log = print
    print(f"[run_real] arm solver: {robot.kin.solver}")
    vision_url = os.environ.get("VISION_URL")
    try:
        skill.check(robot.name, vision_url)
    except skills.MissingRequirement as e:
        if f"built for robot {skill.robot}" not in str(e) or "needs" in str(e):
            raise SystemExit(str(e))
        print(f"[run_real] note: {skill.path} was built for robot {skill.robot}; running it on {robot.name} (the real robot)")
    access = {**skill.access(), "confirm_moves": a.confirm, "local_review": True}
    # the base moves unless --arm (or an arm-only skill); an arm-only skill with --start-at drives there first (the
    # skill itself still can't move the base: its access is arm_only)
    base = "hold" if (a.arm or (access.get("arm_only") and not a.start_at)) else a.base_mode
    real = skill.manifest.get("real") or {}  # the skill's own defaults on the real robot: its map, the place it starts at
    args = dict(a.arg)
    stage = skill_stage(skill.manifest, args)
    prepare = real.get("ready_for", {}).get(stage, {})
    if prepare and args.get(prepare["arg"], skill.manifest["args"][prepare["arg"]]["default"]) in prepare["values"]:
        a.ready = True
    if stage in real.get("current_pose_stages", []):
        if a.start_at or a.ready:
            raise SystemExit("this stage starts from the current grasp; home or navigation would disturb it")
        a.no_start_at = True
    if a.speed is None:
        a.speed = real.get("speed", "slow")
    if a.map is None and real.get("map"):
        a.map = str(REPO / real["map"]) if not Path(real["map"]).is_absolute() else real["map"]
        print(f"[run_real] the skill's map: {a.map}")
    if a.start_at is None and not a.no_start_at and base != "hold":
        a.start_at = default_start_place(skill.manifest, args)
    if a.start_at:
        print(f"[run_real] the skill starts at {a.start_at} (--no-start-at: where the robot is)")
    if a.arm and not access.get("arm_only"):
        print("[run_real] --arm: the base holds; act's base part is held where the base is")
        access["base_hold"] = True
    if a.base:
        print("[run_real] --base: the arm holds; act moves the base only, act_arm/act_joints are refused")
        access["arm_hold"] = True
    out = a.out or RUNS / f"{skill.path.replace('/', '-')}__{time.strftime('%m%d-%H%M%S')}{'_dry' if a.dry_run else ''}"
    cams = access.get("cameras")
    try:  # arm only (--arm): the base's speed is 0 and its profile isn't checked
        speed = robot.speed(a.speed, arm=a.arm_speed, base=a.base_speed, use_base=base != "hold")
        if base == "odometry":
            from chefbot.interface.limits import odometry_base_check

            odometry_base_check(speed.base_max_vel)
    except ValueError as e:
        raise SystemExit(f"[run_real] {e}")
    if a.map and (base != "mocap" and base is not True):
        print("[run_real] --map applies to the base in mocap mode; this run's base mode: " + str(base))
    host = RealHost(robot, speed, out, dry_run=a.dry_run, confirm=a.confirm, base=base, url=a.url,
                    cameras=cams if isinstance(cams, list) else ([] if cams is False else None),
                    flange_z_min=a.flange_z_min, evidence=a.evidence, base_map=a.map)  # fmt: skip
    host.point_window = a.point_window
    if real.get("arm_barriers_at"):
        from chefbot.environments.real.build_map import load_places

        try:
            station = load_places(a.map)[real["arm_barriers_at"]]
            host.add_station_barriers(station["arm_barriers"])
        except BaseException:
            host.close()
            raise
    if a.ready or (a.start_at and not a.keep_arm):  # driving to a start place: the arm to ready first, tucked, not reaching out as the base moves
        try:
            empty_width = real.get("empty_hand_start_stages", {}).get(stage)
            if empty_width is not None:
                hand = host.proprio()
                if hand["gripper_closed_cmd"] and hand["gripper_width_m"] > empty_width:
                    raise SystemExit("This skill requires an empty hand before moving to ready.")
            host.go_ready()
        except BaseException:
            host.close()
            raise
    if a.start_at:
        from chefbot.environments.real.build_map import load_places

        if not a.map:
            host.close()
            raise SystemExit("[run_real] --start-at needs --map (the place is one of the map's)")
        place = load_places(a.map).get(a.start_at)
        if place is None:
            host.close()
            raise SystemExit(f"[run_real] no place {a.start_at!r} in {a.map} (places: {sorted(load_places(a.map))})")
        print(f"[run_real] the base to {a.start_at}: ({place['x']:.3f}, {place['y']:.3f}) facing {place['yaw_deg']:.1f} deg")
        if a.confirm and not a.dry_run:
            input("Enter to drive the base there (Ctrl-C stops) ")
        try:
            host.go_to_place(place["x"], place["y"], place["yaw_deg"])
        except BaseException:
            host.close()
            raise
    ledger = M.Ledger(out / "model_ledger.jsonl", a.model_usd)
    vision = M.Vision(vision_url) if access.get("vision") else None
    steps = a.steps if a.steps is not None else real.get("control_steps", LIMITS["control_steps"])
    limits = {**LIMITS, "model_usd": a.model_usd, "think_s": a.think_s, "control_steps": steps}
    print(f"[run_real] {skill.path} on the real robot ({robot.name}, speed {speed.name}) with {dict(a.arg)}; out {out}")
    try:
        result = run_episode(host, None, 0, skill.dir, out, ledger, vision, access, interface=skill.interface, limits=limits,
                             record=False, tag="real", args=dict(a.arg) or None)  # fmt: skip
    finally:
        host.close()
    print(json.dumps({k: result[k] for k in ("end", "returned", "steps", "robot_time_s", "think_s", "model_usd", "n_llm", "n_vision", "n_observe")}, indent=1))
    if result.get("handoff"):
        print(json.dumps({"handoff": result["handoff"]}))
    print(f"[run_real] files in {out}")


if __name__ == "__main__":
    main()
