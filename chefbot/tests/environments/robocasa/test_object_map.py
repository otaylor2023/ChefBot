"""Jack's kitchen object map in RoboCasa (environments/robocasa/object_map.py): the tops found in the scene (the fridge's
shelves among them), and the sweep, which maps every object of the fridge job where it really is from the cameras
alone (the tomato on a fridge shelf, seen only once the fridge is opened)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("robocasa")

from chefbot.agent.config import AgentConfig  # noqa: E402
from chefbot.agent.tools.registry import ToolRegistry  # noqa: E402
from chefbot.agent.world.map import WorldMap  # noqa: E402
from chefbot.environments.robocasa.object_map import SimObjectMap, explore  # noqa: E402
from chefbot.scripts import envs  # noqa: E402
from chefbot.scripts.explore_sim import truth  # noqa: E402

JOB = Path(__file__).resolve().parents[4] / "chefbot/jobs/tomato_egg_fridge.yaml"


def test_the_sweep_maps_every_object_where_it_is_the_fridge_too():
    run = envs.robocasa(JOB, 0, "off")
    try:
        start = WorldMap([e for e in run.world_map.list() if e.kind != "object"], run.world_map.frame)
        registry = ToolRegistry(run.robot, run.detector, start, AgentConfig.load())
        om = SimObjectMap(run.robot._env)
        assert any(c.fixture == "fridge" for c in om.counters) and any(c.name == "stove" for c in om.counters)
        sweep = explore(om, run.robot, lambda tool, **a: registry.dispatch(tool, a), log=lambda s: None)
        assert all(stop["reached"] for stop in sweep), json.dumps(sweep)
        kitchen = om.world_map(start)
        mapped = {e.name: e.inside for e in kitchen.list() if e.kind == "object"}
        assert mapped == truth(run), (mapped, truth(run))  # tomato: fridge, the rest on counter_1
        assert {e.name for e in kitchen.list() if e.kind == "fixture"} == {e.name for e in start.list()}
    finally:
        run.robot.stop()
