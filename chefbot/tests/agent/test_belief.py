"""The object map as a belief (agent/world/belief.py): confidence from source, age and misses; objects in closed
containers are not lost by looking at the door; maps saved for the next run carry it; the executor's KITCHEN
shows only what the current steps need."""

import math

from chefbot.agent.config import AgentConfig
from chefbot.agent.logging.run_log import read_timeline
from chefbot.agent.tools.registry import ToolRegistry
from chefbot.agent.world import belief
from chefbot.agent.world.map import MapEntry, WorldMap, named_in
from chefbot.environments.symbolic.perception import SymbolicDetector
from chefbot.environments.symbolic.robot import SymbolicRobot
from chefbot.environments.symbolic.world import World
from chefbot.interface.types import Pose2D
from chefbot.scripts import kitchen_size
from chefbot.scripts.run_agent import REPO

STIR_FRY, LAYOUT = REPO / "chefbot/jobs/stir_fry.yaml", REPO / "maps/robocasa_layout002_style002"


def test_confidence_decays_with_time_and_with_each_miss_but_time_alone_never_loses_it():
    put = MapEntry("mug", (0, 0), kind="object", inside="counter_1", source="you", seen_t=0.0)
    assert belief.confidence(put, 0.0) == 1.0 and belief.band(1.0) == "sure"
    assert math.isclose(belief.confidence(put, belief.HALF_LIFE_S), 0.5) and belief.band(0.5) == "probably"
    assert belief.confidence(put, belief.HALF_LIFE_S, closed=True) > 0.7  # in a closed fridge: slower
    assert belief.confidence(put, 1e6) == belief.FLOOR  # a day later: in doubt, not lost
    mapped = MapEntry("egg", (0, 0), kind="object", inside="counter_1")
    assert belief.confidence(mapped, 0.0) == belief.BASE["map"]
    assert belief.band(belief.confidence(MapEntry("egg", (0, 0), kind="object", misses=1), 0.0)) == "maybe"
    assert belief.band(belief.confidence(MapEntry("egg", (0, 0), kind="object", misses=2), 0.0)) == "lost"
    assert belief.confidence(MapEntry("counter_1", (0, 0)), 1e6) == 1.0  # fixtures do not move


def test_old_map_files_load_and_a_saved_map_carries_the_belief_into_the_next_run(tmp_path):
    old = {"fixtures": {"counter_1": {"location": [1, 0]}}, "objects": {"mug": {"location": [1, 0], "in": "counter_1"}}}
    mug = WorldMap.from_dict(old).get("mug")
    assert (mug.source, mug.conf, mug.misses, mug.note) == ("map", None, 0, None)
    m = WorldMap.from_dict(old)
    m.put(MapEntry("mug", (1, 0), kind="object", inside="counter_1", source="you", seen_t=100.0))
    m.put(MapEntry("cup", (1, 0), kind="object", inside="counter_1", source="seen", seen_t=0.0, misses=3))
    m.save(tmp_path / "kitchen.yaml", now=100.0)
    saved = (tmp_path / "kitchen.yaml").read_text()
    assert "source: you" in saved and "conf: 1.0" in saved and "cup" not in saved  # lost for good: not kept
    again = WorldMap.load(tmp_path / "kitchen.yaml").get("mug")
    assert again.source == "map" and math.isclose(again.conf, belief.PRIOR, rel_tol=1e-3) and again.note == "you put it there last run"  # fades for the wall-clock moments since saved
    assert WorldMap.load(tmp_path / "kitchen.yaml").to_dict()["objects"]["mug"] == {"location": [1.0, 0.0], "in": "counter_1"}


def _kitchen(*objects):
    world = World.load("default", [dict(o) for o in objects])
    robot = SymbolicRobot(world, Pose2D(3.0, 2.0, -math.pi / 2))
    registry = ToolRegistry(robot, SymbolicDetector(robot), WorldMap.from_dict(world.map_dict()), AgentConfig.load())
    nav = registry.tools
    nav.now = lambda: world.t
    return world, nav


def test_looking_at_a_closed_fridge_does_not_lose_what_is_inside_but_an_empty_counter_does():
    world, nav = _kitchen({"name": "egg", "in": "fridge"}, {"name": "mug", "on": "counter_1"})
    nav.go_to("fridge")
    for _ in range(3):
        nav.detect(["egg"])
    assert nav.not_found == {} and "egg" not in nav.missing() and nav.enclosed("egg")
    world.remove("mug")
    nav.go_to("counter_1")
    nav.detect(["mug"])
    assert nav.not_found == {"mug": 1} and belief.band(nav.confidence("mug")) == "maybe"
    assert "did not find it (1x)" in nav.describe_where("mug")
    nav.detect(["mug"])
    assert nav.missing() == {"mug"} and nav._map.get("mug") is not None  # in doubt, still on the map
    world.add({"name": "mug", "on": "counter_1"})  # back
    nav.detect(["mug"])
    assert nav.missing() == set() and nav._map.get("mug").misses == 0 and nav._map.get("mug").source == "seen"
    view = {r["name"]: r for r in nav.belief_view()}
    assert view["mug"]["band"] == "sure" and view["egg"]["enclosed"] and view["egg"]["in"] == "fridge"


def test_named_in_matches_exact_names_and_plural_labels():
    entries = WorldMap.from_dict({"fixtures": {"counter_1": {"location": [0, 0]}, "counter_2": {"location": [1, 0]}},
                                  "objects": {n: {"location": [0, 0], "in": "counter_1"}
                                              for n in ("egg", "egg_2", "pan", "egg_cracker", "potato")}}).list()  # fmt: skip
    assert named_in("Crack the eggs into the pan on counter_2", entries) == {"egg", "egg_2", "pan", "counter_2"}
    assert named_in("use egg_2 and the egg cracker", entries) == {"egg_2", "egg_cracker"}
    assert named_in("the pot and the pancakes", entries) == set()


def test_the_executors_kitchen_shows_what_the_steps_need_and_counts_the_rest():
    state, nav = kitchen_size.build(STIR_FRY, LAYOUT, 30)
    relevant = "\n".join(state._kitchen_lines(state._focus(), state._kitchen_max_chars))
    full = "\n".join(state._kitchen_lines())
    assert "pan" in relevant and "apple_1" not in relevant and "+35 other objects the steps do not name" in relevant
    assert "apple_1" in full and "apple_1" in state.kitchen_text()  # the planner plans the whole recipe: all of it
    assert len(relevant) < len(full)
    assert all(f in relevant for f in ("fridge", "sink", "counter_2"))  # every place stays a go_to target
    state._kitchen_max_chars = 400  # a cap: the least needed objects join the count
    capped = state._kitchen_lines(state._focus(), 400)
    assert sum(len(x) + 1 for x in capped) <= 400 or "pan" not in "\n".join(capped)


def test_an_object_you_put_down_long_ago_or_looked_for_and_missed_is_marked_less_sure():
    state, nav = kitchen_size.build(STIR_FRY, LAYOUT, 0)
    pan = nav._map.get("pan")
    nav._map.put(MapEntry("pan", pan.location, kind="object", inside=pan.inside, source="you", seen_t=0.0))
    nav.kitchen.put("pan", pan.inside, "you", 0.0)
    state._clock.t = belief.HALF_LIFE_S
    assert "pan (probably; you put it here 30:00 ago)" in "\n".join(state._kitchen_lines(state._focus()))
    tomato = nav._map.get("tomato")
    nav._map.put(MapEntry("tomato", tomato.location, kind="object", inside=tomato.inside, misses=1, seen_t=state._clock.t))
    kitchen = "\n".join(state._kitchen_lines(state._focus()))
    assert "tomato (maybe; looked here 1x, not seen)" in kitchen and "missing" not in kitchen
    state._clock.t += belief.HALF_LIFE_S  # and no sight of it since: given up on
    assert "missing: tomato (map said counter_1; not found there)" in "\n".join(state._kitchen_lines(state._focus()))


def test_the_belief_is_logged_when_it_changes(tmp_path):
    from chefbot.tests.agent.test_loop import call, session

    s, runner, llm, robot = session(tmp_path, [call("detect", classes=["egg"]), call("finish", summary="x", abandon=True)])
    s.registry.tools._detector.objects = [o for o in s.registry.tools._detector.objects if o[0] != "egg"]
    runner.run()  # the egg is not where the map has it: less sure of it after the look
    records = [r for r in read_timeline(s.log.dir) if r["kind"] == "belief"]
    assert [r["turn"] for r in records] == [0, 1, 2]  # before the run, then after each action
    before, after = (next(o for o in r["objects"] if o["name"] == "egg") for r in records[:2])
    assert {"in", "source", "conf", "band", "misses", "xy"} <= set(before)
    assert before["conf"] == 0.8 and after["misses"] == 1 and after["band"] == "maybe"
    egg = records[1]["map"]["objects"]["egg"]  # the trace viewer's shape
    assert egg["in"] == "counter_1" and egg["band"] == "maybe" and 0 < egg["confidence"] < 0.4
