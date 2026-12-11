"""The appliance tools in the symbolic kitchen: cover / uncover a pot with a lid, check_doneness, the toaster's cycle,
and that the tools only the chefbot library adds stay out of jack's runs.

Lids are the chefbot library's (kitchen_symbolic.yaml `lids:`; the kinds are read when the kitchen module is
imported), so the lid tests run in a child process with CHEFBOT_LIBRARY=chefbot (test_under_the_chefbot_library).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from chefbot import library, skills
from chefbot.agent.config import AgentConfig
from chefbot.agent.tools.registry import SKILLS, ToolRegistry
from chefbot.agent.world.map import WorldMap
from chefbot.environments.symbolic.scenario import Scenario
from chefbot.environments.symbolic.world import Timing, World
from chefbot.interface.types import Detection, MotionStatus

T = Timing.load()
REPO = Path(__file__).resolve().parents[4]
NEW_TOOLS = {"cover", "uncover", "check_doneness", "crack"}
chefbot_only = pytest.mark.skipif(library.selected() != "chefbot", reason="runs under the chefbot library (child process)")


def scenario(tmp_path, objects: str) -> Scenario:
    task = tmp_path / "t.yaml"
    task.write_text("name: t\ngoal: g\nsteps: [{id: s1, goal: g, done_when: d}]\n"
                    f"symbolic: {{start: {{x: 2.9, y: 0.95, yaw_deg: -90}}, objects: [{objects}]}}\n")  # fmt: skip
    return Scenario.load(task)


def registry(sc: Scenario) -> ToolRegistry:
    extra = [skills.load("cover/robotapi_v1"), skills.load("uncover/robotapi_v1")]
    return ToolRegistry(sc.robot, sc.detector, WorldMap.from_dict(sc.map), AgentConfig.load(),
                        robot_skills=list(SKILLS.values()) + extra)  # fmt: skip


# -- any library ----------------------------------------------------------------------------------------------------


def test_a_toaster_run_in_one_second_steps_ends_toasted():
    """The agent's waits advance time a second at a time: the full cycle's heat still makes toast."""
    w = World.load("default", [{"name": "bread", "in": "toaster"}])
    w.set_power("toaster", True)
    for _ in range(int(T.toaster_cycle) + 2):
        w.advance(1.0)
    assert "toaster: off" in w.describe() and "bread: cook state = toasted" in w.describe()


def test_check_doneness_names_the_food_and_its_stages(tmp_path):
    sc = scenario(tmp_path, "{name: pan, on: burner_1}, {name: egg, in: pan}")
    sc.world.set_power("burner_1", True)
    sc.world.advance(dict(T.cooking["egg"])["set"] + 5)
    foods = sc.detector.doneness(Detection("pan", sc.world.position("pan")))
    assert foods == [{"label": "egg", "stage": "set", "stages": ["raw", "cooking", "set", "overcooked"]}]
    assert sc.detector.doneness(Detection("toaster", sc.world.position("toaster"))) == []


@pytest.mark.skipif(library.selected() == "chefbot", reason="what jack's runs are offered")
def test_jack_runs_are_not_offered_the_chefbot_librarys_tools(tmp_path):
    sc = scenario(tmp_path, "{name: pan, on: burner_1}")
    offered = {s["function"]["name"] for s in registry(sc).schemas}
    assert not offered & NEW_TOOLS
    assert library.gated_tools() == NEW_TOOLS | {"cut", "add_ingredient", "drain"}   # + the chefbot_abstract library's


@pytest.mark.skipif(library.selected() == "chefbot", reason="what jack's runs are offered")
def test_jacks_kitchen_planner_session_is_what_it_was():
    from chefbot import agents
    from chefbot.agents.session import Session

    for env in ("symbolic", "robocasa"):
        session = Session.open(agents.load("kitchen_planner"), env=env)
        assert [s.name for s in session.skills] == ["align", "close", "go_to", "lift_out", "lower_into", "open", "pick_up",
                                                    "place", "pour", "release", "squeeze", "stir", "turn_off", "turn_on"]
        assert session.tools == ("detect", "nearby", "holding", "get_pose", "wait", "get_status", "stop", "complete",
                                 "set_status", "add_step", "skip_step", "request_replan", "finish", "set_timer",
                                 "cancel_timer", "watch", "recall_lessons", "note_lesson")  # fmt: skip
        # recall_lessons, note_lesson: listed, but offered only in a run with a lessons file (run_agent --lessons)


def test_under_the_chefbot_library():
    """Runs this file's chefbot-only tests in a child process that selects the chefbot library."""
    if library.selected() == "chefbot":
        pytest.skip("this process is the chefbot one")
    env = {**os.environ, "CHEFBOT_LIBRARY": "chefbot", "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__], cwd=REPO, env=env,
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-2000:]
    assert " passed" in out.stdout and "skipped" in out.stdout


# -- the chefbot library ----------------------------------------------------------------------------------------------


@chefbot_only
def test_the_chefbot_librarys_runs_get_cover_uncover_and_check_doneness(tmp_path):
    sc = scenario(tmp_path, "{name: pot, on: burner_1}")
    offered = {s["function"]["name"] for s in registry(sc).schemas}
    assert NEW_TOOLS - {"crack"} <= offered and "crack" not in offered  # crack: RoboCasa only (its own egg cracker here)


@chefbot_only
def test_cover_and_uncover_a_pot(tmp_path):
    sc = scenario(tmp_path, "{name: pot, on: burner_1}, {name: pot_lid, kind: pot lid, on: stove}, {name: egg, in: pot}")
    reg, w = registry(sc), sc.world
    assert reg.dispatch("detect", {"classes": ["pot", "pot lid"]}).success
    result = reg.dispatch("cover", {"id": "pot"})
    assert result.success, result.message
    assert "pot: covered by pot_lid" in w.describe() and "pot_lid: on pot" in w.describe()
    assert reg.tools.kitchen.where["pot_lid"].value == "pot"  # the agent believes it too
    assert reg.dispatch("cover", {"id": "pot"}).message.endswith("already covered with the pot lid)")
    # Nothing goes into a covered pot.
    w.add({"name": "tomato", "on": "counter_2"})
    assert w.can_place("tomato", "pot") == "the pot is covered: uncover it first"
    result = reg.dispatch("uncover", {"id": "pot"})
    assert result.success, result.message
    assert "pot: uncovered" in w.describe() and "pot_lid: on stove" in w.describe()
    lid = reg.tools.kitchen.where.get("pot_lid")
    assert lid is None or lid.value != "pot"  # and no longer believes it on the pot (set down beside it)


@chefbot_only
def test_cover_uses_the_lid_in_the_gripper_and_refuses_anything_else(tmp_path):
    sc = scenario(tmp_path, "{name: pot, on: burner_1}, {name: lid, kind: pot lid, on: stove}, {name: spoon, on: stove}")
    robot, w = sc.robot, sc.world
    w.move("spoon", None)
    robot.set_cover(Detection("pot", w.position("pot")), True)
    assert robot.wait().status == MotionStatus.ALREADY_HOLDING
    w.move("spoon", "stove")
    w.move("lid", None)
    robot.set_cover(Detection("pot", w.position("pot")), True)
    assert robot.wait().status == MotionStatus.SUCCESS and w.held is None and w.covered("pot") == "lid"


@chefbot_only
def test_food_in_a_covered_pot_heats_faster(tmp_path):
    sc = scenario(tmp_path, "{name: pot, on: burner_1}, {name: pot_2, kind: pot, on: burner_2},"
                            " {name: lid, kind: pot lid, on: pot}, {name: egg, in: pot}, {name: egg_2, kind: egg, in: pot_2}")  # fmt: skip
    w = sc.world
    assert w.covered("pot") == "lid" and w.covered("pot_2") is None
    w.set_power("burner_1", True)
    w.set_power("burner_2", True)
    w.advance(100)
    assert w.things["egg"].heat == pytest.approx(100 * T.covered_rate) and w.things["egg_2"].heat == pytest.approx(100)


@chefbot_only
def test_check_doneness_through_the_tool(tmp_path):
    sc = scenario(tmp_path, "{name: pan, on: burner_1}, {name: egg, in: pan}")
    reg = registry(sc)
    reg.dispatch("detect", {"classes": ["pan"]})
    assert reg.dispatch("check_doneness", {"id": "pan"}).message == "In pan: egg: raw (stages: raw, cooking, set, overcooked)."
    assert reg.dispatch("check_doneness", {"id": "nothing"}).error == "unknown_id"


@chefbot_only
def test_the_covered_egg_job_succeeds_with_a_scripted_run():
    """chefbot/jobs/covered_egg.yaml, by tool calls a policy could make (no LLM), judged by the job's success rules."""
    from chefbot.environments.success import check_success

    sc = Scenario.load(REPO / "chefbot" / "jobs" / "covered_egg.yaml")
    reg, called = registry(sc), []

    def call(tool, **args):
        result = reg.dispatch(tool, args)
        assert result.success, f"{tool}({args}): {result.message}"
        called.append(tool)
        return result

    def fetch(thing, label, to, to_label):
        call("go_to", place=thing), call("detect", classes=[label]), call("align", id=thing), call("pick_up", id=thing)
        call("go_to", place=to), call("detect", classes=[to_label]), call("align", id=to), call("place", id=to)

    fetch("saucepan", "saucepan", "burner_1", "burner")
    fetch("egg", "egg", "saucepan", "saucepan")
    call("go_to", place="saucepan_lid"), call("detect", classes=["saucepan lid"]), call("align", id="saucepan_lid")
    call("pick_up", id="saucepan_lid")
    call("go_to", place="saucepan"), call("detect", classes=["saucepan", "burner"]), call("align", id="saucepan")
    call("cover", id="saucepan")
    call("turn_on", id="burner_1")
    while "egg: set" not in call("check_doneness", id="saucepan").message:
        sc.clock.sleep(10.0)
    call("uncover", id="saucepan")
    call("turn_off", id="burner_1")
    verdict = check_success(sc.task["symbolic"]["success"], sc.world.describe().splitlines(), called)
    assert verdict["success"], (verdict, sc.world.describe())
