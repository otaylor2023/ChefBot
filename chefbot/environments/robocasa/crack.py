"""Cracking an egg into a pan, pot or bowl in RoboCasa: scripted, as lids are (lids.py).

RoboCasa has no egg cracker and no cracked egg, so the robot holds the egg itself: it stands in front of the vessel
(align), holds the egg over it, and crack() empties it in. Here that is: the egg body is set inside the vessel's
opening, resting on its floor, tinted yolk-yellow so the video shows the change, and remembered as cracked
(env.cracked, by root body). From then on the kitchen (kitchen_state.py) reports it as "<egg>: cracked" and cooks it
on the cracked egg's stages (timing.yaml: set sooner than a whole egg fried in its shell).

What it does not model: the shell, the white spreading, two eggs merging. A cracked egg stays one body.
"""

from __future__ import annotations

import numpy as np

from chefbot.environments.robocasa import lids
from chefbot.environments.robocasa.env import RoboCasaEnv
from chefbot.environments.robocasa.objects import object_points
from chefbot.environments.robocasa.spawn import _ray_down

YOLK = (1.0, 0.78, 0.18, 1.0)
EGG = "egg"


def cracked(env: RoboCasaEnv) -> set[int]:
    """Root bodies of the eggs cracked so far in this episode."""
    if not hasattr(env, "cracked"):
        env.cracked = set()
    return env.cracked


def is_cracked(env: RoboCasaEnv, body: int) -> bool:
    return int(env.model.body_rootid[body]) in cracked(env)


def crack_into(env: RoboCasaEnv, egg: int, vessel: int) -> None:
    """Set the egg on the vessel's floor, in the middle of its opening, and mark it cracked. Call with env.lock held."""
    model = env.model
    middle, _, rim = lids.opening(env, vessel)
    floor = float(object_points(env, vessel)[:, 2].min())
    geom, z = _ray_down(env, float(middle[0]), float(middle[1]), rim + 0.15)
    vroot = int(model.body_rootid[vessel])
    if geom >= 0 and int(model.body_rootid[model.geom_bodyid[geom]]) == vroot:
        floor = z  # the inside of its bottom, not the underside
    lids.place_upright(env, egg, middle, floor)
    root = int(model.body_rootid[egg])
    looks = _looks(env)
    for g in range(model.ngeom):
        if int(model.body_rootid[model.geom_bodyid[g]]) == root:
            looks.setdefault(g, (int(model.geom_matid[g]), model.geom_rgba[g].copy()))
            model.geom_matid[g] = -1  # its own colour, not its material's
            model.geom_rgba[g] = YOLK
    cracked(env).add(root)


def uncrack_all(env: RoboCasaEnv) -> None:
    """Every egg whole again, with its own colours (env.reset_scene). Call with env.lock held."""
    for g, (matid, rgba) in _looks(env).items():
        env.model.geom_matid[g] = matid
        env.model.geom_rgba[g] = rgba
    _looks(env).clear()
    cracked(env).clear()


def _looks(env: RoboCasaEnv) -> dict[int, tuple[int, np.ndarray]]:
    """geom -> (material, rgba) of the cracked eggs before they were tinted."""
    if not hasattr(env, "_egg_looks"):
        env._egg_looks = {}
    return env._egg_looks
