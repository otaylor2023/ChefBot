"""Free: how big the KITCHEN block is (no LLM), full map vs the relevance-filtered view, as distractor
objects are added to a RoboCasa layout's map.

    python -m chefbot.scripts.kitchen_size --job stir_fry --map maps/robocasa_layout002_style002 --objects 0 10 30 60

The map: the layout's semantic map (fixtures and its own objects), the job's RoboCasa objects on its counters,
and N distractors of RoboCasa kinds spread over the counters, the fridge and the other places. The plan is
the job's; the first step is set active. Sizes are characters (tokens ~ chars / 4: no tokenizer is installed,
and no token-count API is called).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from chefbot.agent.config import AgentConfig
from chefbot.agent.harnesses.plan_loop.context import TaskState
from chefbot.agent.plan.model import Plan
from chefbot.agent.plan.store import PlanStore
from chefbot.agent.tools.nav import NavTools
from chefbot.agent.world.map import WorldMap
from chefbot.scripts.run_agent import REPO

DISTRACTORS = ["apple", "banana", "bottled water", "can", "cup", "mug", "bowl", "plate", "lemon", "onion", "potato",
               "carrot", "bread", "cheese", "milk", "yogurt", "knife", "spatula", "ladle", "sponge", "kettle", "jar"]  # fmt: skip


class _Clock:
    def __init__(self, t: float = 120.0):
        self.t = t

    def now(self) -> float:
        return self.t


def build(job: Path, map_dir: Path, n: int, seed: int = 0, seen: bool = False) -> tuple[TaskState, NavTools]:
    """seen: the distractors are not on the map but were found by detects during the run (the KITCHEN then
    says when each was seen), as with a benchmark's hidden objects; otherwise they are on the start map."""
    import yaml

    raw = yaml.safe_load((map_dir / "semantic_map.yaml").read_text())
    task = yaml.safe_load(job.read_text())
    fixtures = raw["fixtures"]
    counters = [f for f in fixtures if f.startswith("counter")]
    places = counters + [f for f in ("fridge", "sink", "microwave", "dishwasher") if f in fixtures]
    objects = dict(raw.get("objects") or {})
    rng = random.Random(seed)
    for spec in (task.get("robocasa") or {}).get("objects") or []:
        name = spec["category"]
        objects.setdefault(name, {"location": fixtures[counters[0]]["location"], "in": counters[0]})
    counts: dict[str, int] = {}
    for i in range(n):
        kind = DISTRACTORS[i % len(DISTRACTORS)]
        counts[kind] = counts.get(kind, 0) + 1
        place = rng.choice(places)
        objects[f"{kind.replace(' ', '_')}_{counts[kind]}"] = {"location": fixtures[place]["location"], "in": place}
    world_map = WorldMap.from_dict({**raw, "objects": objects})
    clock = _Clock()
    nav = NavTools(None, None, world_map, AgentConfig.load())
    nav.now = clock.now
    if seen:
        from chefbot.agent.world.kitchen import SEEN

        for name, spec in objects.items():
            if name not in (raw.get("objects") or {}) and "_" in name and name.rsplit("_", 1)[1].isdigit():
                nav.kitchen.put(name, spec["in"], SEEN, rng.uniform(0, clock.t))
    store = PlanStore(Plan.from_dict(task), clock.now)
    store.set_status(store.live.steps[0].id, "active")
    state = TaskState(store, None, None, nav, None, world_map, clock)
    return state, nav


def sizes(job: Path, map_dir: Path, n: int, seen: bool = False) -> dict:
    state, _ = build(job, map_dir, n, seen=seen)
    relevant = "\n".join(state._kitchen_lines(state._focus(), state._kitchen_max_chars))
    full = "\n".join(state._kitchen_lines())
    planner = state.kitchen_text()
    return {"objects": len([e for e in state._map.list() if e.kind == "object"]), "full_chars": len(full),
            "relevant_chars": len(relevant), "planner_chars": len(planner),
            "cut": round(1 - len(relevant) / len(full), 3)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", default="stir_fry")
    parser.add_argument("--map", type=Path, default=REPO / "maps/robocasa_layout002_style002")
    parser.add_argument("--objects", type=int, nargs="+", default=[0, 10, 30, 60])
    parser.add_argument("--seen", action="store_true", help="the distractors were found during the run, not mapped")
    parser.add_argument("--show", type=int, help="print the relevant KITCHEN block for this many distractors")
    args = parser.parse_args()
    job = REPO / f"chefbot/jobs/{args.job}.yaml"
    if args.show is not None:
        state, _ = build(job, args.map, args.show, seen=args.seen)
        print("\n".join(state._kitchen_lines(state._focus(), state._kitchen_max_chars)))
        return
    print(json.dumps([{"distractors": n, **sizes(job, args.map, n, args.seen)} for n in args.objects], indent=1))


if __name__ == "__main__":
    main()
