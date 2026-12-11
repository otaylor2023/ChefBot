"""Explore a RoboCasa kitchen before cooking in it: the sweep (environments/robocasa/object_map.py: stops along every
counter and the stove, then the fridge opened and looked into) builds Jack's object map from the cameras, and the
kitchen the agent starts from is written beside it, with the fixtures and only the objects the cameras placed.

    python -m chefbot.scripts.explore_sim --task chefbot/jobs/tomato_egg_fridge.yaml [--out runs/explore_sim/<name>]
    python -m chefbot.scripts.chat --env robocasa --task chefbot/jobs/tomato_egg_fridge.yaml --memory <out>/kitchen.yaml

Writes <out>/kitchen.yaml (the agent's map: run_agent / chat --memory), objects.json (Jack's objects, as
real_kitchen's), sweep.json (each stop and what it saw) and compare.json (the map against where things really are).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chefbot.agent.config import AgentConfig
from chefbot.agent.tools.registry import ToolRegistry
from chefbot.agent.world.map import WorldMap
from chefbot.environments.robocasa.object_map import SimObjectMap, explore
from chefbot.scripts import envs


def truth(run) -> dict:
    """Where each object really is, from the simulator's state lines ("tomato: inside fridge")."""
    out = {}
    for line in run.observer.observe().text.splitlines():
        name, _, rel = line.partition(": ")
        if rel.startswith(("on ", "inside ")) and "cook state" not in rel:
            out.setdefault(name, rel.split(" ", 1)[1])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Explore a RoboCasa kitchen and write the map the agent starts from.")
    parser.add_argument("--task", type=Path, required=True, help="a job with a robocasa: section")
    parser.add_argument("--out", type=Path, help="default runs/explore_sim/<job>_<time>")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = args.out or Path("runs/explore_sim") / f"{args.task.stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    run = envs.robocasa(args.task, args.seed, "off")
    print("\n  WORLD: RoboCasa: the 3D simulator. Exploring: the cameras map what is where (exact masks, placed by "
          "depth)\n", flush=True)  # fmt: skip
    start = WorldMap([e for e in run.world_map.list() if e.kind != "object"], run.world_map.frame)
    registry = ToolRegistry(run.robot, run.detector, start, AgentConfig.load())

    def call(tool, **tool_args):
        result = registry.dispatch(tool, tool_args)
        print(f"  > {tool}({json.dumps(tool_args)}) -> {'ok' if result.success else result.error}", flush=True)
        return result

    om = SimObjectMap(run.robot._env)
    t0 = time.time()
    sweep = explore(om, run.robot, call, log=lambda s: print(s, flush=True))
    kitchen = om.world_map(start)
    kitchen.save(out / "kitchen.yaml")
    objects = om.objects()
    (out / "objects.json").write_text(json.dumps({"objects": objects}, indent=1, default=str))
    (out / "sweep.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "stops": sweep}, indent=1))
    real = truth(run)
    mapped = {o["label"].replace(" ", "_"): o.get("fixture") for o in objects if o.get("status") == "seen"}
    compare = {name: {"really": where, "mapped": mapped.get(name), "right": mapped.get(name) == where}
               for name, where in real.items()}  # fmt: skip
    (out / "compare.json").write_text(json.dumps(compare, indent=1))
    print("\nTHE MAP AGAINST THE KITCHEN")
    for name, c in compare.items():
        print(f"  {name:<14} really {c['really']:<12} mapped {c['mapped']!s:<12} {'ok' if c['right'] else 'WRONG'}")
    right = sum(c["right"] for c in compare.values())
    print(f"\n{right}/{len(compare)} objects mapped where they are · {out}/kitchen.yaml is the map to cook from")
    run.robot.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
