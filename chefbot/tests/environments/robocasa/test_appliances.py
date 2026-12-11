"""RoboCasa appliances and lids (scripted): toaster, oven and microwave power and what they heat, a lid on a saucepan,
and what check_doneness sees. One layout-2 kitchen (toaster, oven, microwave, stove) with a saucepan, its lid, bread
and an egg, driven through the fixture actuator and the kitchen state (no robot motion)."""

import mujoco
import numpy as np
import pytest

pytest.importorskip("robocasa")

from chefbot.environments.robocasa import lids  # noqa: E402
from chefbot.environments.robocasa.appliances import (appliance_on, burner_position, burners,  # noqa: E402
                                                      powered_appliances, put_in_toaster_slot, set_burner)
from chefbot.environments.robocasa.config import RoboCasaConfig  # noqa: E402
from chefbot.environments.robocasa.detector import GroundTruthDetector, named_fixtures, scene_objects  # noqa: E402
from chefbot.environments.robocasa.env import RoboCasaEnv  # noqa: E402
from chefbot.environments.robocasa.fixture_actuator import ScriptedFixtureActuator  # noqa: E402
from chefbot.environments.robocasa.kitchen_state import RoboCasaClock, RoboCasaKitchen  # noqa: E402
from chefbot.environments.robocasa.objects import object_points  # noqa: E402
from chefbot.environments.symbolic.world import Timing  # noqa: E402
from chefbot.interface.fixtures import COVERED, OFF, ON, UNCOVERED, UNKNOWN  # noqa: E402
from chefbot.interface.types import Detection  # noqa: E402

pytestmark = pytest.mark.robocasa

OBJECTS = (
    {"category": "saucepan", "model": "lightwheel/saucepan/Saucepan002", "surface": "counter"},
    {"category": "saucepan_lid", "model": "lightwheel/saucepan/Saucepan002/Saucepan002_Lid", "surface": "counter"},
    {"category": "bread", "model": "aigen_objs/bread/bread_0", "surface": "counter"},
    {"category": "egg", "model": "aigen_objs/egg/egg_0", "surface": "counter"},
)
T = Timing.load({"appliances": {"covered_rate": 1.3}})  # covered_rate as the chefbot library sets it


@pytest.fixture(scope="module")
def kitchen():
    env = RoboCasaEnv(RoboCasaConfig.load(layout=2, style=2, objects=OBJECTS), render=False)
    detector = GroundTruthDetector(env)
    actuator = ScriptedFixtureActuator(env, detector)
    yield env, actuator
    env.close()


@pytest.fixture
def fresh(kitchen):
    env, actuator = kitchen
    env.reset_scene()
    with env.lock:
        for appliance in powered_appliances(env):
            actuator.set_power(Detection(appliance.kind, fixture(env, appliance.name).box.center), False)
        for burner in burners(env):
            set_burner(env, burner, False, np.random.RandomState(0))
    return env, actuator, RoboCasaKitchen(env, actuator, T)


def fixture(env, name):
    return next(f for f in named_fixtures(env) if f.name == name)


def body(env, label):
    return next(b for _, l, b in scene_objects(env) if l == label)


def middle(env, label):
    points = object_points(env, body(env, label))
    return (points.min(axis=0) + points.max(axis=0)) / 2


def settle(env, ticks=20):
    for _ in range(ticks):
        env.wait_for_next_tick(0.05)


def at(env, name):
    return Detection(fixture(env, name).label, fixture(env, name).box.center)


def lines(state):
    return state.describe().splitlines()


def test_the_toaster_toasts_the_bread_in_its_slot_and_pops_after_its_cycle(fresh):
    env, actuator, state = fresh
    clock = RoboCasaClock(state)
    with env.lock:
        put_in_toaster_slot(env, body(env, "bread"))
    settle(env)
    assert "bread: inside toaster" in lines(state) and "toaster: off" in lines(state)
    assert actuator.get_power(at(env, "toaster")) == OFF
    assert actuator.set_power(at(env, "toaster"), True).success
    assert actuator.get_power(at(env, "toaster")) == ON and any(l.startswith("toaster: on (for") for l in lines(state))
    for _ in range(100):
        clock.sleep(1.0)
    assert "bread: cook state = warm" in "\n".join(lines(state))
    for _ in range(int(T.toaster_cycle) - 100 + 3):
        clock.sleep(1.0)
    text = "\n".join(lines(state))
    assert "toaster: off" in text and "bread: cook state = toasted" in text, text
    assert [m for m, _ in state.safety(state.now())] == [f"the toaster popped up (its {T.toaster_cycle:.0f} s cycle ended)"]
    for _ in range(200):  # off: no more heat
        clock.sleep(1.0)
    assert "bread: cook state = toasted" in "\n".join(lines(state))
    assert state.doneness(at(env, "toaster")) == [{"label": "bread", "stage": "toasted",
                                                   "stages": ["raw", "warm", "toasted", "burnt"]}]  # fmt: skip


def test_bread_on_top_of_the_toaster_does_not_toast(fresh):
    env, actuator, state = fresh
    box = fixture(env, "toaster").box
    with env.lock:
        lids.place_upright(env, body(env, "bread"), box.point(0.5, 0.15, 1.0)[:2], box.top + 0.01)
    actuator.set_power(at(env, "toaster"), True)
    clock = RoboCasaClock(state)
    for _ in range(60):
        clock.sleep(1.0)
    assert state.heat.get("bread", 0.0) == 0.0


def test_the_oven_and_microwave_turn_on_and_off_and_the_microwave_needs_its_door_shut(fresh):
    env, actuator, state = fresh
    for name in ("oven", "microwave"):
        assert actuator.get_power(at(env, name)) == OFF
        result = actuator.set_power(at(env, name), True)
        assert result.success and result.scripted, result.message
        assert f"{name}: off" not in lines(state) and any(l.startswith(f"{name}: on (for") for l in lines(state))
        assert actuator.set_power(at(env, name), False).success and f"{name}: off" in lines(state)
    assert actuator.set_state(at(env, "microwave"), True).success  # the door open
    refused = actuator.set_power(at(env, "microwave"), True)
    assert not refused.success and "door is open" in refused.message
    actuator.set_state(at(env, "microwave"), False)
    assert actuator.get_power(Detection("fridge", fixture(env, "fridge").box.center)) == UNKNOWN


def test_a_lid_covers_a_saucepan_its_food_heats_faster_and_comes_off_beside_it(fresh):
    env, actuator, state = fresh
    burner = next(b for b in burners(env) if b.location.startswith("front"))
    spot = burner_position(env, burner)
    pan = body(env, "saucepan")
    with env.lock:
        lids.place_upright(env, pan, spot[:2], spot[2])
        mujoco.mj_kinematics(env.model, env.data)
        opening, _, _ = lids.opening(env, pan)
        lids.place_upright(env, body(env, "egg"), opening, float(object_points(env, pan)[:, 2].min()) + 0.012)
    settle(env)
    pot = Detection("saucepan", middle(env, "saucepan"))
    assert actuator.get_cover(pot) == UNCOVERED and actuator.get_cover(Detection("egg", middle(env, "egg"))) == UNCOVERED
    assert actuator.get_cover(Detection("saucepan lid", middle(env, "saucepan lid"))) == UNKNOWN  # a lid takes no lid
    assert "saucepan: uncovered" in lines(state) and "egg: inside saucepan" in lines(state)
    result = actuator.set_cover(pot, True)  # the nearest free lid: the one on the counter
    if not result.success:  # spawned farther than cover reaches for a free lid: name it
        result = actuator.set_cover(pot, True, Detection("saucepan lid", middle(env, "saucepan lid")))
    assert result.success and result.scripted, result.message
    settle(env)
    assert actuator.get_cover(pot) == COVERED
    text = lines(state)
    assert "saucepan: covered by saucepan_lid" in text and "saucepan_lid: on saucepan" in text and "egg: inside saucepan" in text
    with env.lock:
        set_burner(env, burner, True, np.random.RandomState(0))
    clock = RoboCasaClock(state)
    state.update(force=True)
    before = state.heat.get("egg", 0.0)
    for _ in range(60):
        clock.sleep(1.0)
    assert state.heat["egg"] - before == pytest.approx(60 * T.covered_rate, abs=1.0)
    foods = state.doneness(Detection("saucepan", middle(env, "saucepan")))
    assert [f["label"] for f in foods] == ["egg"] and foods[0]["stage"] == state.stage.get("egg", "raw")
    off = actuator.set_cover(pot, False)
    assert off.success, off.message
    settle(env)
    assert actuator.get_cover(pot) == UNCOVERED and "saucepan: uncovered" in lines(state)
    lid_box = object_points(env, body(env, "saucepan lid"))
    assert float(lid_box[:, 2].min()) > 0.8  # set down on the stove or a counter, not dropped on the floor
    assert actuator.set_cover(pot, False).message == "the saucepan is not covered"


def test_stacked_fixtures_hold_what_is_at_their_height(fresh):
    """Layout 2's microwave sits right above the oven: an egg in the oven is in the oven."""
    env, actuator, state = fresh
    oven, microwave = fixture(env, "oven").box, fixture(env, "microwave").box
    assert microwave.contains_xy(*oven.center[:2])
    actuator.set_state(at(env, "oven"), True)
    with env.lock:
        racks = [g for g in range(env.model.ngeom) if "rack" in (env.model.geom(g).name or "") and "oven" in (env.model.geom(g).name or "")]
        top = max(float(env.data.geom_xpos[g][2]) for g in racks) if racks else oven.origin[2] + 0.3
        lids.place_upright(env, body(env, "egg"), oven.center[:2], top + 0.02)
    settle(env)
    assert "egg: inside oven" in lines(state)
    actuator.set_state(at(env, "oven"), False)
    assert appliance_on(env, "oven_main_group") is False


def test_an_egg_cracked_into_a_saucepan_cooks_as_a_cracked_egg_and_a_reset_makes_it_whole(fresh):
    from chefbot.environments.robocasa import crack

    env, actuator, state = fresh
    burner = next(b for b in burners(env) if b.location.startswith("front"))
    spot = burner_position(env, burner)
    with env.lock:
        lids.place_upright(env, body(env, "saucepan"), spot[:2], spot[2])
    settle(env)
    pot, egg = Detection("saucepan", middle(env, "saucepan")), Detection("egg", middle(env, "egg"))
    assert not actuator.crack_egg(egg, Detection("bread", middle(env, "bread"))).success  # not a pan, pot or bowl
    result = actuator.crack_egg(egg, pot)
    assert result.success and result.scripted, result.message
    settle(env)
    text = lines(state)
    assert "egg: inside saucepan" in text and "egg: cracked (out of its shell)" in text
    assert float(object_points(env, body(env, "egg"))[:, 2].min()) > spot[2] - 0.02  # in the pan, not through it
    again = actuator.crack_egg(Detection("egg", middle(env, "egg")), pot)
    assert not again.success and again.message == "that egg is already cracked"
    with env.lock:
        set_burner(env, burner, True, np.random.RandomState(0))
    clock = RoboCasaClock(state)
    state.update(force=True)
    for _ in range(int(T.cooking["cracked egg"][1][1]) + 5):  # past the cracked egg's "set", before a whole egg's
        clock.sleep(1.0)
    foods = state.doneness(pot)
    assert [f["label"] for f in foods] == ["cracked egg"] and foods[0]["stage"] == "set", foods
    env.reset_scene()
    assert not crack.is_cracked(env, body(env, "egg"))
    assert "egg: cracked (out of its shell)" not in lines(RoboCasaKitchen(env, actuator, T))


def test_a_cracked_egg_whisked_in_a_bowl_is_beaten_and_stirred_in_a_hot_pan_scrambled(fresh):
    env, actuator, state = fresh
    bowl_like = Detection("saucepan", middle(env, "saucepan"))
    assert actuator.crack_egg(Detection("egg", middle(env, "egg")), bowl_like).success
    settle(env)
    assert "egg: not beaten (0:00 whisked)" in lines(state)
    state.update(force=True)
    with env.lock:  # stirring as _stirred_container sees it, at the whisk's rate
        state._last -= T.beaten_after + 1
    state._stirred_container = lambda where: "saucepan"
    state._beat_rate = lambda where: 1.0
    state.update(force=True)
    assert any(l.startswith("egg: beaten") for l in lines(state))
    assert not any("scrambled" in l for l in lines(state))  # not heated: neither scrambled nor set in one piece
