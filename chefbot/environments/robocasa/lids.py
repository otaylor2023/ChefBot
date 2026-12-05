"""Lids: putting one on a pot or saucepan and taking it off, scripted (as doors and knobs are).

A lid is any loose object whose label ends in "lid" (RoboCasa's saucepan_lid: "saucepan lid"). Covering sets the
lid upright over the pot's opening, just above its rim, and physics lets it settle; uncovering sets it down on a
flat, free spot beside the pot. The arm does neither yet: the robot only has to be within reach (robot.py).

The opening of a pot is its interior region (RoboCasa's `reg_int` geom) when the model has one, else the middle of
its bounding box: a saucepan's box includes its long handle, its interior does not.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from chefbot.environments.robocasa.detector import scene_objects
from chefbot.environments.robocasa.env import RoboCasaEnv
from chefbot.environments.robocasa.objects import object_points
from chefbot.environments.robocasa.spawn import _ray_down

_DROP = 0.004  # a lid is set this far above where it rests, then settles
_ON_TOLERANCE = 0.05  # m (xy): a lid whose middle is this close to the opening's middle is on it
_ASIDE_GAP = 0.05  # m between the pot and a lid set aside
_ASIDE_FLATNESS = 0.025  # a burner's grate is not flat, but a lid rests on it


def is_lid(label: str) -> bool:
    return label == "lid" or label.endswith(" lid")


def lids(env: RoboCasaEnv) -> list[tuple[str, int]]:
    """(label, body) of every lid in the scene."""
    return [(label, body) for _, label, body in scene_objects(env) if is_lid(label)]


def opening(env: RoboCasaEnv, body: int) -> tuple[np.ndarray, float, float]:
    """(xy middle, radius, rim height) of a pot's opening."""
    model, data = env.model, env.data
    root = int(model.body_rootid[body])
    points = object_points(env, body)
    lo, hi = points.min(axis=0), points.max(axis=0)
    for geom in range(model.ngeom):
        if int(model.body_rootid[model.geom_bodyid[geom]]) == root and (model.geom(geom).name or "").endswith("reg_int"):
            middle, radius = data.geom_xpos[geom][:2].copy(), float(model.geom_size[geom][0])
            near = np.linalg.norm(points[:, :2] - middle, axis=1) <= radius + 0.03
            return middle, radius, float(points[near, 2].max()) if near.any() else float(hi[2])
    return (lo[:2] + hi[:2]) / 2, float(min(hi[:2] - lo[:2]) / 2), float(hi[2])


def lid_on(env: RoboCasaEnv, lid: int, pot: int) -> bool:
    """The lid rests on the pot: its middle over the opening, its rim near the pot's."""
    middle, radius, rim = opening(env, pot)
    points = object_points(env, lid)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centered = float(np.linalg.norm((lo[:2] + hi[:2]) / 2 - middle)) <= max(_ON_TOLERANCE, 0.5 * radius)
    return centered and rim - 0.08 <= lo[2] <= rim + 0.03


def covering(env: RoboCasaEnv, pot: int) -> int | None:
    """The lid on this pot, if any."""
    return next((body for _, body in lids(env) if lid_on(env, body, pot)), None)


def put_on(env: RoboCasaEnv, lid: int, pot: int) -> None:
    """Set the lid upright over the pot's opening, just above the rim. Call with env.lock held."""
    middle, _, rim = opening(env, pot)
    place_upright(env, lid, middle, rim)


def set_aside(env: RoboCasaEnv, lid: int, pot: int, robot_xy) -> bool:
    """Set the lid down on a flat, free spot beside the pot, nearest the robot first. False if there is none."""
    middle, radius, _ = opening(env, pot)
    pot_points = object_points(env, pot)
    bottom = float(pot_points[:, 2].min())
    lid_points = object_points(env, lid)
    lid_radius = float(np.max(lid_points[:, :2].max(axis=0) - lid_points[:, :2].min(axis=0)) / 2)
    distance = radius + lid_radius + _ASIDE_GAP
    ignore = {int(env.model.body_rootid[lid])}
    spots = []
    for ring, extra in enumerate((0.0, 0.12, 0.24, 0.36)):  # right beside it first, then farther out
        for k in range(16):
            angle = 2 * math.pi * k / 16
            xy = middle + (distance + extra) * np.array([math.cos(angle), math.sin(angle)])
            height = _free_flat(env, xy, lid_radius, bottom, ignore, pot_points)
            if height is not None:
                spots.append((ring, float(np.linalg.norm(xy - np.asarray(robot_xy, dtype=float)[:2])), xy, height))
    if not spots:
        return False
    _, _, xy, height = min(spots, key=lambda s: (s[0], s[1]))
    place_upright(env, lid, xy, height)
    return True


def _free_flat(env, xy, radius, near_z, ignore, pot_points) -> float | None:
    """Height of a flat fixture surface under a disc at xy (nothing loose on it, clear of the pot), or None."""
    model = env.model
    objects = {int(model.body_rootid[body]) for _, _, body in scene_objects(env)} - ignore
    lo, hi = pot_points[:, :2].min(axis=0) - 0.02, pot_points[:, :2].max(axis=0) + 0.02
    heights = []
    for angle in np.linspace(0, 2 * math.pi, 9)[:-1]:
        for r in (0.0, radius):
            x, y = xy[0] + r * math.cos(angle), xy[1] + r * math.sin(angle)
            if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
                return None  # over the pot (its handle)
            geom, z = _ray_down(env, x, y, near_z + 0.4)
            if geom < 0 or geom in env.robot_geoms or int(model.body_rootid[model.geom_bodyid[geom]]) in objects:
                return None
            heights.append(z)
    if max(heights) - min(heights) > _ASIDE_FLATNESS or abs(float(np.mean(heights)) - near_z) > 0.1:
        return None
    return float(max(heights))


def place_upright(env: RoboCasaEnv, body: int, xy, rest_z: float) -> None:
    """Teleport an object upright (keeping its heading) so its middle is over xy and its bottom at rest_z."""
    model, data = env.model, env.data
    root = int(model.body_rootid[body])
    joint = int(model.body_jntadr[root])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"{model.body(root).name} has no free joint")
    address, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
    rotation = data.xmat[root].reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    data.qpos[address + 3 : address + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_kinematics(model, data)
    points = object_points(env, body)
    lo, hi = points.min(axis=0), points.max(axis=0)
    shift = np.array([xy[0] - (lo[0] + hi[0]) / 2, xy[1] - (lo[1] + hi[1]) / 2, rest_z + _DROP - lo[2]])
    data.qpos[address : address + 3] += shift
    mujoco.mj_forward(model, data)
