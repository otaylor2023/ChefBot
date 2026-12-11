"""Spawning a job's objects in another kitchen: on the counter by the stove, inside the fridge or a cabinet, and the
dry run's reach check on the result (the simulator, no LLM)."""

from __future__ import annotations

import pytest

pytest.importorskip("robosuite")
pytest.importorskip("robocasa")

from chefbot.bench.scenes import check_scene  # noqa: E402
from chefbot.bench.variants import Scene, write_variant  # noqa: E402
from chefbot.environments.robocasa.config import RoboCasaConfig  # noqa: E402
from chefbot.environments.robocasa.detector import named_fixtures  # noqa: E402
from chefbot.environments.robocasa.env import RoboCasaEnv  # noqa: E402
from chefbot.environments.robocasa.spawn import _box_gap  # noqa: E402

pytestmark = pytest.mark.robocasa


def test_near_stove_takes_the_counter_closest_to_it_and_a_cabinet_shelf():
    objects = ({"category": "pan", "model": "pan/pan_24", "surface": "counter", "near": "stove"},
               {"category": "tomato", "model": "tomato/tomato_0", "inside": "cabinet"})  # fmt: skip
    env = RoboCasaEnv(RoboCasaConfig.load(layout=5, style=5, seed=0, objects=objects), render=False)
    try:
        fixtures = named_fixtures(env)
        stove = next(f for f in fixtures if f.label == "stove").box.center[:2]
        counters = sorted((f for f in fixtures if f.label == "counter"), key=lambda f: _box_gap(f.box, stove))
        pan, tomato = env.spawn_report
        assert pan["fixture"] == counters[0].name
        assert tomato["label"] == "cabinet" and tomato["xyz"][2] > 1.0  # a wall cabinet's shelf
    finally:
        env.close()


def test_dry_run_check_of_a_variant(tmp_path):
    _, path, _ = write_variant("fried_sausage", Scene.from_dict({"layout": 7}), tmp_path)
    r = check_scene(path, 0)
    assert r["valid"], r["problems"]
    assert len(r["objects"]) == 3 and all(o["reachable"] for o in r["objects"]) and r["burners_reachable"] >= 1
