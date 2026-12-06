"""Free tracking eval of the agent's object belief (no LLM): the symbolic kitchen, a scripted patrol, and
disturbances behind the robot's back; the belief is scored against the truth after every look.

    python -m chefbot.scripts.belief_eval --seeds 20 --objects 12 30

The patrol goes to a place and detects with no classes (every label it knows), around the kitchen in a
random order; at the fridge and the cabinets the script opens the door before the look and closes it after,
some of the time (DOOR_P), as a robot fetching something would. Every DISTURB_EVERY looks someone moves an
object to another place (counters, table, into the fridge or a cabinet), takes one away, or puts a new one down.

Scores, over every look of every run (an object's "place" is the fixture it is ultimately on or in):
    place_acc    objects in the kitchen whose believed place is right and not given up as lost
    sure_wrong   objects shown as sure (conf >= 0.75) whose believed place is wrong: the stale map
    lost_wrong   objects given up as lost (missing) that are in fact where the map has them (in a closed container)
    brier        mean (confidence - right)^2 over believed objects (lower is better); a belief without
                 confidence (the code before map belief) counts 1 for kept objects and 0 for missing ones
Runs on any checkout that has NavTools.missing() (the code before this belief, too): with no
NavTools.confidence, it scores the old rule.
"""

from __future__ import annotations

import argparse
import json
import random

from chefbot.agent.config import AgentConfig
from chefbot.agent.tools.registry import ToolRegistry
from chefbot.agent.world.map import WorldMap
from chefbot.environments.symbolic.robot import SymbolicRobot
from chefbot.environments.symbolic.perception import SymbolicDetector
from chefbot.environments.symbolic.world import Rates, World
from chefbot.interface.types import Pose2D

KINDS = ["mug", "bowl", "plate", "cup", "pan", "pot", "knife", "spatula"]
SURFACES = ["counter_1", "counter_2", "table"]
CLOSED = ["fridge", "cabinet_1", "cabinet_2"]
LOOKS, DISTURB_EVERY, DOOR_P = 60, 3, 0.5


def _place_of(world: World, name: str) -> str | None:
    fixture = world.fixture_of(name)
    return fixture.name if fixture is not None else None


def run(seed: int, n_objects: int) -> dict:
    rng = random.Random(seed)
    objects = []
    for i in range(n_objects):
        kind = KINDS[i % len(KINDS)]
        place = rng.choice(SURFACES + CLOSED)
        objects.append({"name": f"{kind}_{i}", "kind": kind, ("in" if place in CLOSED else "on"): place})
    world = World.load("default", objects)
    robot = SymbolicRobot(world, Pose2D(3.0, 2.0, -1.57), Rates(), None)
    registry = ToolRegistry(robot, SymbolicDetector(robot), WorldMap.from_dict(world.map_dict()), AgentConfig.load())
    nav = registry.tools
    nav.now = lambda: world.t
    scores = {"looks": 0, "objects": 0, "place_right": 0, "sure": 0, "sure_wrong": 0, "lost": 0, "lost_wrong": 0,
              "brier_sum": 0.0, "believed": 0}  # fmt: skip
    added = 0
    for look in range(LOOKS):
        if look and look % DISTURB_EVERY == 0:
            things = [t for t in world.things]
            what = rng.random()
            if what < 0.6 and things:  # moved somewhere else
                name = rng.choice(things)
                world.move(name, rng.choice([p for p in SURFACES + CLOSED if p != _place_of(world, name)]))
            elif what < 0.8 and things:  # taken away
                world.remove(rng.choice(things))
            else:  # a new one put down
                added += 1
                kind = rng.choice(KINDS)
                place = rng.choice(SURFACES + CLOSED)
                world.add({"name": f"{kind}_new{added}", "kind": kind, ("in" if place in CLOSED else "on"): place})
        place = rng.choice(SURFACES + CLOSED)
        nav.go_to(place)
        door = place in CLOSED and rng.random() < DOOR_P
        if door:
            world.fixtures[place].open = True
        nav.detect(None)
        if door:
            world.fixtures[place].open = False
            nav.detect([world.fixtures[place].label])  # sees it closed again
        _score(world, nav, scores)
    return scores


def _score(world: World, nav, scores: dict) -> None:
    gone = nav.missing()
    conf_of = getattr(nav, "confidence", None)
    believed = {e.name: e for e in nav._map.list() if e.kind == "object"}
    scores["looks"] += 1
    for name in world.things:
        scores["objects"] += 1
        entry = believed.get(name)
        if entry is not None and name not in gone and entry.inside == _place_of(world, name):
            scores["place_right"] += 1
    for name, entry in believed.items():
        right = name in world.things and entry.inside == _place_of(world, name)
        conf = conf_of(name) if conf_of is not None else (0.0 if name in gone else 1.0)
        scores["believed"] += 1
        scores["brier_sum"] += (conf - right) ** 2
        if name in gone:
            scores["lost"] += 1
            scores["lost_wrong"] += right
        elif conf >= 0.75:
            scores["sure"] += 1
            scores["sure_wrong"] += not right


def summary(runs: list[dict]) -> dict:
    total = {k: sum(r[k] for r in runs) for k in runs[0]}
    return {
        "runs": len(runs),
        "place_acc": round(total["place_right"] / total["objects"], 3),
        "sure_wrong": round(total["sure_wrong"] / max(1, total["sure"]), 3),
        "lost_wrong": round(total["lost_wrong"] / max(1, total["lost"]), 3),
        "brier": round(total["brier_sum"] / total["believed"], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--objects", type=int, nargs="+", default=[12, 30])
    args = parser.parse_args()
    out = {n: summary([run(seed, n) for seed in range(args.seeds)]) for n in args.objects}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
