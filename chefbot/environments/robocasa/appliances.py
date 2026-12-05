"""Burners: where they are and what turns them on (the stove's knob joints).

Burners are numbered burner_1, burner_2, ... per stove in RoboCasa's location
order (front left, front right, ...): the same names on the semantic map, in
the observer's text, and for the agent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from robocasa.models.fixtures.stove import STOVE_LOCATIONS, Stove

from chefbot.environments.robocasa.env import RoboCasaEnv


@dataclass(frozen=True)
class Burner:
    name: str  # "burner_1"
    stove: str  # RoboCasa fixture name
    location: str  # "front_left", ...
    site: str  # the burner's place site


def burners(env: RoboCasaEnv) -> list[Burner]:
    out = []
    for sim_name, fixture in sorted(env.suite.fixtures.items()):
        if not isinstance(fixture, Stove):
            continue
        for location in STOVE_LOCATIONS:
            site = f"{fixture.naming_prefix}burner_{location}_place_site"
            if fixture.knob_joints.get(location) is None or _site_id(env, site) < 0:
                continue
            out.append(Burner(f"burner_{len(out) + 1}", sim_name, location, site))
    return out


def burner_position(env: RoboCasaEnv, burner: Burner) -> np.ndarray:
    return env.data.site_xpos[_site_id(env, burner.site)].copy()


def burner_on(env: RoboCasaEnv, burner: Burner) -> bool:
    return bool(env.suite.fixtures[burner.stove].is_burner_on(env.suite, burner.location))


def set_burner(env: RoboCasaEnv, burner: Burner, on: bool, rng: np.random.RandomState) -> None:
    stove = env.suite.fixtures[burner.stove]
    stove.set_knob_state(env.suite, rng, knob=burner.location, mode="on" if on else "off")
    stove.update_state(env.suite)  # the flame


def nearest_burner(env: RoboCasaEnv, position, radius: float = 0.15) -> Burner | None:
    position = np.asarray(position, dtype=float)
    best, best_d = None, radius
    for burner in burners(env):
        d = float(np.linalg.norm(burner_position(env, burner)[:2] - position[:2]))
        if d <= best_d:
            best, best_d = burner, d
    return best


def _site_id(env: RoboCasaEnv, name: str) -> int:
    import mujoco

    return int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, name))


# -- Powered appliances: toaster, oven, microwave ------------------------------------------------------------------
#
# Scripted like the burners' knobs: turn_on sets the control RoboCasa simulates (the toaster's lever, the oven's
# temperature knob, the microwave's running flag). RoboCasa runs its own toaster cycle in physics steps (500 steps,
# then the lever pops); our run time can skip ahead without physics (RoboCasaClock), so a toaster's on/off is ours
# (kitchen_state.py ends its cycle after timing.yaml's toaster_cycle) and the lever only shows it.

POWERED_KINDS = ("toaster", "oven", "microwave")
_OVEN_ON = 0.5  # temperature knob (0..1) a plain turn_on sets: about 180 C
_OVEN_ON_ABOVE = 0.05  # knob above this: the oven is on
_POWER = "_chefbot_power"  # our on/off on a RoboCasa toaster fixture


@dataclass(frozen=True)
class Appliance:
    name: str  # ChefBot map name: "toaster", "oven", "microwave_2"
    sim_name: str  # RoboCasa fixture name
    kind: str  # one of POWERED_KINDS


def powered_appliances(env: RoboCasaEnv) -> list[Appliance]:
    """The kitchen's toasters, ovens and microwaves, under their map names."""
    from chefbot.environments.robocasa.detector import named_fixtures

    return [Appliance(f.name, f.sim_name, f.label) for f in named_fixtures(env) if f.label in POWERED_KINDS]


def appliance_kind(fixture) -> str | None:
    from robocasa.models.fixtures.microwave import Microwave
    from robocasa.models.fixtures.oven import Oven
    from robocasa.models.fixtures.toaster import Toaster

    for cls, kind in ((Toaster, "toaster"), (Oven, "oven"), (Microwave, "microwave")):
        if isinstance(fixture, cls):
            return kind
    return None


def appliance_on(env: RoboCasaEnv, sim_name: str) -> bool:
    fixture = env.suite.fixtures[sim_name]
    kind = appliance_kind(fixture)
    if kind == "toaster":
        return bool(getattr(fixture, _POWER, False))
    if kind == "oven":
        joint = fixture._joint_names["temperature"]
        return float(fixture.get_joint_state(env.suite, [joint])[joint]) > _OVEN_ON_ABOVE
    if kind == "microwave":
        return bool(fixture._turned_on)
    return False


def set_appliance(env: RoboCasaEnv, sim_name: str, on: bool) -> str | None:
    """Turn an appliance on or off. Returns why it cannot, or None."""
    fixture = env.suite.fixtures[sim_name]
    kind = appliance_kind(fixture)
    if kind == "toaster":
        setattr(fixture, _POWER, bool(on))
        show_toaster_lever(env, sim_name)
    elif kind == "oven":
        fixture.set_temperature(env.suite, _OVEN_ON if on else 0.0)
    elif kind == "microwave":
        if on and fixture.is_open(env.suite, th=0.05):
            return "the microwave door is open: close it first"
        fixture._turned_on = bool(on)
    else:
        return "not an appliance that turns on"
    return None


def show_toaster_lever(env: RoboCasaEnv, sim_name: str) -> None:
    """Put the toaster's levers down while it is on, up when off (RoboCasa lets them up after its own cycle)."""
    fixture = env.suite.fixtures[sim_name]
    value = 1.0 if getattr(fixture, _POWER, False) else 0.0
    for pair in fixture._slot_pairs:
        fixture.set_lever(env.suite, pair, value)



def put_in_toaster_slot(env: RoboCasaEnv, body: int, slot: int = 0) -> None:
    """Scripted setup (tests, demos): stand a slice of bread on edge on the floor of a toaster's slot, its thin side
    across the slot. The arm cannot do this yet (no placement for toaster slots). Call with env.lock held."""
    import math

    import mujoco

    from chefbot.environments.robocasa.objects import object_points

    toaster = next(f for f in env.suite.fixtures.values() if appliance_kind(f) == "toaster")
    model, data = env.model, env.data
    floor = model.geom(f"{toaster.naming_prefix}{toaster._slots[slot]}_floor").id
    x, y, z = data.geom_xpos[floor]
    root = int(model.body_rootid[body])
    joint = int(model.body_jntadr[root])
    address, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
    axis = data.geom_xmat[floor].reshape(3, 3)[:, 1]  # the slot's long axis: a quarter turn about it
    data.qpos[address + 3 : address + 7] = [math.cos(math.pi / 4), *(math.sin(math.pi / 4) * axis)]
    data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_kinematics(model, data)
    points = object_points(env, body)
    lo, hi = points.min(axis=0), points.max(axis=0)
    data.qpos[address : address + 3] += [x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, z + 0.006 - lo[2]]
    mujoco.mj_forward(model, data)
