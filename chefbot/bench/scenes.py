"""The free dry run of a scene: build the RoboCasa kitchen a variant job asks for, spawn its objects, build its map
(into the cache the run will use), and check that the robot could get at every object and every burner: a stance on
free floor, reachable by A* from where the base starts, from which the arm reaches the point (the align skill's own
choice, robot.py _run_align, without driving). No LLM, no rendering.
"""

from __future__ import annotations

import dataclasses
import time
import traceback
from pathlib import Path

import numpy as np


def stance_for(robot, target) -> tuple[object | None, str]:
    """The base pose align would drive to for `target` (world xyz), or (None, why not). Mirrors Robot._run_align."""
    from chefbot.robot.nav.goal import select_standoff, standoff_candidates

    cfg = robot._cfg
    here = robot.get_base_pose()
    start = robot._free_start(here)
    if start is None:
        escaped = robot._out_of_collision(here)
        start = robot._free_start(escaped) if escaped is not None else None
    if start is None:
        return None, "the base starts in collision with no way out"
    clear = robot._space.with_margin(cfg.safety_margin)
    target = np.asarray(target, dtype=float)

    def try_at(point) -> object | None:
        cands = [c for c in standoff_candidates((float(point[0]), float(point[1])), cfg.standoff_min, cfg.standoff_max,
                                                cfg.standoff_rings, cfg.standoff_angles) if clear.is_free(c.x, c.y, c.yaw)]  # fmt: skip
        return select_standoff(robot._planner, start, point, cands, robot._reachability, closeness=cfg.standoff_closeness)

    goal = try_at(target)
    toward = np.array([start.x, start.y]) - target[:2]
    if goal is None and np.linalg.norm(toward) > 1e-6:
        for shift in (0.05, 0.10):  # robot.py _NEAR_SIDE: work on the near side of a wide target
            near = target.copy()
            near[:2] += shift * toward / np.linalg.norm(toward)
            goal = try_at(near)
            if goal is not None:
                break
    if goal is None:
        return None, "no collision-free base pose puts it within arm reach"
    return goal, ""


def fridge_opens(stack, map_dir: Path) -> tuple[bool, str]:
    """The robot's own tools, scripted (as explore_sim's sweep): go to the fridge, find its handle, align, open, close.
    (opened, the step that failed)."""
    from chefbot.agent.config import AgentConfig
    from chefbot.agent.tools.registry import ToolRegistry
    from chefbot.agent.world.map import WorldMap
    from chefbot.environments.robocasa.build_map import SEMANTIC_MAP_FILE

    from chefbot.environments.robocasa.detector import named_fixtures

    world_map = WorldMap.load(Path(map_dir) / SEMANTIC_MAP_FILE)
    tools = ToolRegistry(stack.robot, stack.detector, world_map, AgentConfig.load())
    fridge = next((f.name for f in named_fixtures(stack.env) if f.label == "fridge"), "fridge")
    r = tools.dispatch("go_to", {"place": fridge})
    if not r.success:
        return False, f"go_to fridge: {r.error}"
    found = tools.dispatch("detect", {"classes": ["fridge handle"]}).data.get("detections", [])
    handle = next((d["id"] for d in found if d["label"] == "fridge handle"), None)
    if handle is None:
        return False, "no fridge handle seen from the fridge"
    for tool in ("align", "open"):
        r = tools.dispatch(tool, {"id": handle})
        if not r.success:
            return False, f"{tool} {handle}: {r.error}"
    tools.dispatch("close", {"id": fridge})
    return True, ""


def check_scene(task_path: Path, seed: int = 0, rebuild_map: bool = False) -> dict:
    """Build the variant's scene and check it. {valid, problems, objects: [{object, fixture, xyz, reachable, stance}],
    burners_reachable, fixtures (name -> center, to compare seeds), map_dir, seconds}."""
    from chefbot.bench.variants import map_dir_for
    from chefbot.environments.robocasa.appliances import burner_position, burners
    from chefbot.environments.robocasa.build_map import GRID_FILE, build_map
    from chefbot.environments.robocasa.config import RoboCasaConfig
    from chefbot.environments.robocasa.detector import named_fixtures
    from chefbot.environments.robocasa.env import RoboCasaEnv
    from chefbot.environments.robocasa.serve import wire_stack
    from chefbot.environments.symbolic.scenario import load_yaml
    from chefbot.robot.config import RobotConfig

    t0 = time.time()
    task = load_yaml(task_path)
    rc = task["robocasa"]
    layout, style = int(rc.get("layout", 1)), int(rc.get("style", rc.get("layout", 1)))
    name = task.get("name", Path(task_path).stem)
    out = {"task": name, "task_file": str(task_path), "layout": layout, "style": style, "seed": seed, "valid": False,
           "problems": [], "objects": [], "burners": 0, "burners_reachable": 0, "fixtures": {}}  # fmt: skip
    config = RoboCasaConfig.load(layout=layout, style=style, seed=seed)
    config = dataclasses.replace(config, objects=tuple(dict(o) for o in rc.get("objects") or ()))
    env = None
    try:
        try:
            env = RoboCasaEnv(config, render=False)
        except Exception as e:  # noqa: BLE001  (RoboCasa's scene builder or our spawn)
            out["problems"].append(f"scene does not build: {type(e).__name__}: {str(e)[:200]}")
            return out
        out["fixtures"] = {f.name: [round(float(c), 2) for c in f.box.center[:2]] for f in named_fixtures(env)}
        if not any(f.startswith("stove") for f in out["fixtures"]):
            out["problems"].append("no stove")
        map_dir = map_dir_for(name, layout, style)
        if rebuild_map or not (map_dir / GRID_FILE).exists():
            build_map(env, map_dir)
        out["map_dir"] = str(map_dir)
        stack = wire_stack(env, map_dir, RobotConfig.load())
        robot = stack.robot
        try:
            for spawned in getattr(env, "spawn_report", []):
                body = env.suite.obj_body_id[spawned["object"]]
                xyz = env.data.xpos[body].copy()  # where it came to rest
                pose, why = stance_for(robot, xyz)
                fell = float(spawned["xyz"][2]) - float(xyz[2]) > 0.05
                row = {**spawned, "rest_xyz": [round(float(c), 3) for c in xyz], "reachable": pose is not None,
                       "stance": [round(pose.x, 2), round(pose.y, 2)] if pose is not None else None, "why": why, "fell": fell}  # fmt: skip
                out["objects"].append(row)
                if fell:
                    out["problems"].append(f"{spawned['object']} fell off {spawned['fixture']} after spawning")
                elif pose is None:
                    out["problems"].append(f"{spawned['object']} on {spawned['fixture']}: {why}")
            bs = burners(env)
            out["burners"] = len(bs)
            out["burners_reachable"] = sum(stance_for(robot, burner_position(env, b))[0] is not None for b in bs)
            if bs and not out["burners_reachable"]:
                out["problems"].append("no burner reachable")
            if any(o["inside"] and o["label"] == "fridge" for o in out["objects"]):
                out["fridge_opens"], why = fridge_opens(stack, map_dir)
                if not out["fridge_opens"]:
                    out["problems"].append(f"the fridge does not open for the robot: {why}")
            if any(o["inside"] and o["label"] == "cabinet" for o in out["objects"]):
                out["notes"] = ["a cabinet's door is not opened by the dry run: whether the robot can is unchecked"]
        finally:
            robot.stop()
        out["valid"] = not out["problems"]
        return out
    except Exception as e:  # noqa: BLE001
        out["problems"].append(f"check failed: {type(e).__name__}: {e}")
        out["traceback"] = traceback.format_exc()[-1500:]
        return out
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        if env is not None:
            env.close()


def main() -> int:
    """One scene check in its own process (scripts/bench.py runs each like this: MuJoCo and RoboCasa keep global state)."""
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-map", action="store_true")
    a = ap.parse_args()
    print(json.dumps(check_scene(a.task, a.seed, a.rebuild_map), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
