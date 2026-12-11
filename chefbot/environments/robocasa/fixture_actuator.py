"""ScriptedFixtureActuator: open and close RoboCasa fixtures by setting their
door / drawer joints directly (MANIP_SPEC §6.3), turn burners and appliances
(toaster, oven, microwave) on and off, and cover / uncover pots with a lid
(lids.py). No arm involved yet."""

from __future__ import annotations

import mujoco
import numpy as np

from chefbot.environments.robocasa.detector import GroundTruthDetector
from chefbot.environments.robocasa.env import RoboCasaEnv
from chefbot.environments.robocasa import crack, lids
from chefbot.environments.robocasa.appliances import (POWERED_KINDS, appliance_kind, appliance_on, burner_on,
                                                      nearest_burner, set_appliance, set_burner)  # fmt: skip
from chefbot.environments.robocasa.detector import scene_objects
from chefbot.interface.fixtures import CLOSED, COVERED, OFF, ON, OPEN, UNCOVERED, UNKNOWN, FixtureActuator
from chefbot.interface.types import ActuationResult, Detection

# Which compartment of a fridge a label refers to.
_COMPARTMENT = {"freezer handle": "freezer"}
_OPEN_FRACTION = 0.9  # a joint this far along its range counts as open
_SWEEP_STEPS = 8
_LOCATE_RADIUS = 1.5
_SAME_SPOT = 0.05
_POINT_SPACING = 0.04
_HEIGHT_BAND = (0.05, 1.8)  # as the occupancy grid: what the base and arm can run into
_POT_MATCH = 0.2  # m: a detection names the pot of its label nearest it, within this
VESSELS = {"pan", "pot", "saucepan", "bowl"}  # what crack_egg empties an egg into
_LID_REACH = 1.0  # m (xy) from the pot: the free lids cover() may take when none is named or held


def door_joints(fixture, compartment: str = "fridge") -> list[str]:
    """Names of the joints that open `fixture`: its doors, or a drawer's slide."""
    infos = getattr(fixture, "_joint_infos", None) or {}
    for attribute in (f"_{compartment}_door_joint_names", "door_joint_names"):
        names = getattr(fixture, attribute, None)
        if names:
            return [n for n in names if n in infos]
    return [n for n in infos if "slide" in n.lower() or "door" in n.lower()]


def moved_geoms(env: RoboCasaEnv, joint_names: list[str]) -> list[int]:
    """Collision geoms on the bodies that `joint_names` move."""
    model = env.model
    moving = {int(model.jnt_bodyid[model.joint(name).id]) for name in joint_names}
    geoms = []
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        while body != 0 and body not in moving:
            body = int(model.body_parentid[body])
        if body != 0:
            geoms.append(geom)
    return geoms


class ScriptedFixtureActuator(FixtureActuator):
    def __init__(self, env: RoboCasaEnv, detector: GroundTruthDetector):
        self._env = env
        self._detector = detector
        # Where each handle was detected when its fixture was last actuated: a
        # handle moves with its door, so a later call may still name the old spot.
        self._actuated_from: list[tuple[str, np.ndarray, str]] = []  # (label, position, sim fixture)
        self._rng = np.random.RandomState(0)  # RoboCasa picks a knob angle within "on"

    def get_power(self, appliance: Detection) -> str:
        with self._env.lock:
            if appliance.label == "burner":
                burner = nearest_burner(self._env, appliance.position_world)
                return UNKNOWN if burner is None else (ON if burner_on(self._env, burner) else OFF)
            sim_name = self._appliance(appliance)
            return UNKNOWN if sim_name is None else (ON if appliance_on(self._env, sim_name) else OFF)

    def set_power(self, appliance: Detection, on: bool) -> ActuationResult:
        env = self._env
        with env.lock:
            if appliance.label == "burner":
                burner = nearest_burner(env, appliance.position_world)
                if burner is None:
                    return ActuationResult(False, True, f"the {appliance.label} cannot be turned on or off here")
                set_burner(env, burner, on, self._rng)
                mujoco.mj_forward(env.model, env.data)
                return ActuationResult(True, True, f"{burner.name} is now {'on' if on else 'off'} (scripted)", fixture=burner.name)
            sim_name = self._appliance(appliance)
            if sim_name is None:
                return ActuationResult(False, True, f"the {appliance.label} cannot be turned on or off here")
            why = set_appliance(env, sim_name, on)
            if why is not None:
                return ActuationResult(False, True, why, fixture=sim_name)
            mujoco.mj_forward(env.model, env.data)
        return ActuationResult(True, True, f"the {appliance.label} is now {'on' if on else 'off'} (scripted)", fixture=sim_name)

    def _appliance(self, detection: Detection) -> str | None:
        """Sim name of the toaster / oven / microwave a detection refers to."""
        if detection.label not in POWERED_KINDS:
            return None
        item = self._detector.locate(detection, radius=_LOCATE_RADIUS)
        if item is None or not item.fixture or appliance_kind(self._env.suite.fixtures[item.fixture]) is None:
            return None
        return item.fixture

    # -- lids ---------------------------------------------------------------------

    def get_cover(self, target: Detection) -> str:
        with self._env.lock:
            pot = self._pot(target)
            if pot is None:
                return UNKNOWN
            return COVERED if lids.covering(self._env, pot) is not None else UNCOVERED

    def set_cover(self, target: Detection, covered: bool, lid: Detection | None = None) -> ActuationResult:
        env = self._env
        with env.lock:
            pot = self._pot(target)
            if pot is None:
                return ActuationResult(False, True, f"the {target.label} is not a pot or pan that takes a lid")
            on = lids.covering(env, pot)
            if not covered:
                if on is None:
                    return ActuationResult(True, True, f"the {target.label} is not covered")
                robot_xy = env.get_state().base_pose.xy
                if not lids.set_aside(env, on, pot, robot_xy):
                    return ActuationResult(False, True, f"no free spot beside the {target.label} to set its lid down")
                return ActuationResult(True, True, f"took the {self._label(on)} off the {target.label} and set it down beside it (scripted)")
            if on is not None:
                return ActuationResult(True, True, f"the {target.label} is already covered with the {self._label(on)}")
            body = self._lid(lid, pot)
            if body is None:
                named = f"no {lid.label} where it was seen" if lid is not None else f"no free lid within reach of the {target.label}"
                return ActuationResult(False, True, named)
            lids.put_on(env, body, pot)
        return ActuationResult(True, True, f"the {target.label} is now covered with the {self._label(body)} (scripted)")

    # -- eggs -----------------------------------------------------------------------

    def crack_egg(self, egg: Detection, target: Detection) -> ActuationResult:
        """The egg at `egg` (the one in the gripper) cracked into the pan, pot or bowl `target` names (crack.py)."""
        env = self._env
        with env.lock:
            vessel = self._pot(target)
            if vessel is None or target.label not in VESSELS:
                return ActuationResult(False, True, f"the {target.label} is not a pan, pot or bowl to crack an egg into")
            if lids.covering(env, vessel) is not None:
                return ActuationResult(False, True, f"the {target.label} is covered: uncover it first")
            body = self._nearest_object(crack.EGG, egg.position_world, 0.3)
            if body is None:
                return ActuationResult(False, True, "no egg in the gripper")
            if crack.is_cracked(env, body):
                return ActuationResult(False, True, "that egg is already cracked")
            crack.crack_into(env, body, vessel)
        return ActuationResult(True, True, f"cracked the egg into the {target.label} (scripted)")

    # -- abstract actions (environments/abstract_ops.py) -----------------------------------------------------

    kitchen = None  # the RoboCasaKitchen (scripts/envs.py sets it): names objects and holds the abstract state

    def abstract_action(self, action: str, target: Detection, params: dict) -> ActuationResult:
        """cut / add on the object `target` names. ActuationResult.fixture carries the refusal's reason code."""
        from chefbot.environments.abstract_ops import AbstractError

        if self.kitchen is None:
            return ActuationResult(False, True, "no kitchen state for abstract actions", fixture="unsupported")
        try:
            return ActuationResult(True, True, self.kitchen.abstract_do(action, target, params))
        except AbstractError as e:
            return ActuationResult(False, True, f"[{e.code}] {e}", fixture=e.code)

    def _pot(self, detection: Detection) -> int | None:
        """Body of the (non-lid) loose object a detection names: same label, nearest its middle."""
        if lids.is_lid(detection.label):
            return None
        return self._nearest_object(detection.label, detection.position_world, _POT_MATCH)

    def _lid(self, lid: Detection | None, pot: int) -> int | None:
        env = self._env
        if lid is not None:
            return self._nearest_object(lid.label, lid.position_world, 0.4) if lids.is_lid(lid.label) else None
        # The nearest lid that is on no other pot (or in the gripper).
        middle, _, _ = lids.opening(env, pot)
        held = env.grasped_bodies()
        pots = [body for _, label, body in scene_objects(env) if not lids.is_lid(label) and body != pot]
        free = []
        for _, body in lids.lids(env):
            if int(env.model.body_rootid[body]) in held or any(lids.lid_on(env, body, other) for other in pots):
                continue
            distance = float(np.linalg.norm(self._middle(body)[:2] - middle))
            if distance <= _LID_REACH:
                free.append((distance, body))
        return min(free)[1] if free else None

    def _nearest_object(self, label: str, position, radius: float) -> int | None:
        position = np.asarray(position, dtype=float)
        best, best_distance = None, radius
        for _, object_label, body in scene_objects(self._env):
            if object_label != label:
                continue
            distance = float(np.linalg.norm(self._middle(body) - position))
            if distance <= best_distance:
                best, best_distance = body, distance
        return best

    def _middle(self, body: int) -> np.ndarray:
        from chefbot.environments.robocasa.objects import object_points

        points = object_points(self._env, body)
        return (points.min(axis=0) + points.max(axis=0)) / 2 if len(points) else self._env.data.xpos[body].copy()

    def _label(self, body: int) -> str:
        return next((label for _, label, b in scene_objects(self._env) if b == body), "lid")

    def get_state(self, fixture: Detection) -> str:
        with self._env.lock:
            found = self._resolve(fixture)
            if found is None:
                return UNKNOWN
            return OPEN if self._fraction(found[2]) >= _OPEN_FRACTION else CLOSED

    def set_state(self, fixture: Detection, open: bool) -> ActuationResult:
        env = self._env
        with env.lock:
            found = self._resolve(fixture)
            if found is None:
                return ActuationResult(False, True, f"{fixture.label} is not an openable fixture")
            name, label, joints = found
            self._actuated_from = [entry for entry in self._actuated_from if entry[2] != name]
            if open:
                position = np.asarray(fixture.position_world, dtype=float).copy()
                self._actuated_from.append((fixture.label, position, name))
            self._set_fraction(env.data, joints, 1.0 if open else 0.0)
            for joint in joints:
                env.data.qvel[env.model.jnt_dofadr[env.model.joint(joint).id]] = 0.0
            mujoco.mj_forward(env.model, env.data)
            obstacle = self._floor_points(env.data, moved_geoms(env, joints)) if open else None
        state = "open" if open else "closed"
        return ActuationResult(True, True, f"the {label} is now {state} (scripted)", name, obstacle)

    def swept_xy(self, fixture: Detection, open: bool) -> np.ndarray | None:
        env = self._env
        with env.lock:
            found = self._resolve(fixture)
            if found is None:
                return None
            _, _, joints = found
            geoms = moved_geoms(env, joints)
            scratch = mujoco.MjData(env.model)
            scratch.qpos[:] = env.data.qpos
            start, goal = self._fraction(joints), 1.0 if open else 0.0
            points = []
            for fraction in np.linspace(start, goal, _SWEEP_STEPS + 1):
                self._set_fraction(scratch, joints, float(fraction))
                mujoco.mj_kinematics(env.model, scratch)
                points.append(self._floor_points(scratch, geoms))
        return np.concatenate(points) if points else None

    # -- internals --------------------------------------------------------------

    def _resolve(self, detection: Detection) -> tuple[str, str, list[str]] | None:
        """(sim fixture name, fixture label, joints) for an openable fixture or handle."""
        position = np.asarray(detection.position_world, dtype=float)
        name = label = None
        # The handle of a fixture that was opened from exactly here: that fixture.
        for seen_label, seen_at, fixture_name in self._actuated_from:
            if seen_label == detection.label and np.linalg.norm(seen_at - position) <= _SAME_SPOT:
                name = fixture_name
        if name is None:
            # Otherwise the nearest thing with that label (a handle may have moved with its door).
            item = self._detector.locate(detection, radius=_LOCATE_RADIUS)
            if item is None or not item.fixture:
                return None
            name, label = item.fixture, item.owner_label
        fixture = self._env.suite.fixtures[name]
        joints = door_joints(fixture, _COMPARTMENT.get(detection.label, "fridge"))
        if not joints:
            return None
        return name, label or self._detector.fixture_label(name), joints

    def _range(self, joint: str) -> tuple[float, float]:
        """(closed, open) joint values."""
        low, high = self._env.model.joint(joint).range
        return (float(low), float(high)) if abs(low) <= abs(high) else (float(high), float(low))

    def _fraction(self, joints: list[str]) -> float:
        """How open the fixture is: 0 closed .. 1 open (the least open of its joints)."""
        model, data = self._env.model, self._env.data
        fractions = []
        for joint in joints:
            closed, opened = self._range(joint)
            value = float(data.qpos[model.jnt_qposadr[model.joint(joint).id]])
            fractions.append((value - closed) / (opened - closed) if opened != closed else 0.0)
        return min(fractions)

    def _set_fraction(self, data: mujoco.MjData, joints: list[str], fraction: float) -> None:
        model = self._env.model
        for joint in joints:
            closed, opened = self._range(joint)
            data.qpos[model.jnt_qposadr[model.joint(joint).id]] = closed + fraction * (opened - closed)

    def _floor_points(self, data: mujoco.MjData, geoms: list[int]) -> np.ndarray:
        """xy of the given geoms' bounding boxes, for the part within the height band."""
        model = self._env.model
        clouds = []
        for geom in geoms:
            center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
            axes = [
                center[i] + np.linspace(-half[i], half[i], max(2, int(2 * half[i] / _POINT_SPACING) + 2))
                for i in range(3)
            ]
            local = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            clouds.append(world[(world[:, 2] >= _HEIGHT_BAND[0]) & (world[:, 2] <= _HEIGHT_BAND[1]), :2])
        return np.concatenate(clouds) if clouds else np.zeros((0, 2))
