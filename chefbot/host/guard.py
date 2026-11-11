"""The command guard: every command the robot layer sends to the hardware passes here first. One copy, for the real
robot and every simulated one (chefbot/host/layer.py).

Every arm command is checked, and refused with SafetyStop if any check fails: the joints inside their limits
(interface/workspace.py LIMITS, MARGIN / 2 in), no part of the arm in the keep-out of the robot's own parts (the
embodiment's body: the pole, the camera on its clamp; embodiments/constraints.py) or within its plate clearance of the
base's plate (an arm already inside may move out, never deeper), the flange below `flange_z_min` over the plate (within
its outline; beyond it a table may be at the plate's height or lower), nothing near the floor (arm base frame), no two
of the arm's own links nearer than embodiments/self_collision.py GUARD_M (an arm already nearer may move apart). The
controller steers clear of the same body (embodiments/motion.py), a few cm further out: this guard is the backstop.
The arm is commanded by joints only: pose targets are refused (each joint command is checked; the hardware's own
Cartesian controller is never used).

The base moves only with base=True (an arm-only run's base holds: its targets are swallowed, and the controller is told
the base got them). Gripper commands are clamped as the robot's gripper driver clamps them (onboard/robot_io.py:
width 0 .. 0.08 m, speed 0.01 .. 0.1 m/s, force 0.1 .. 70 N), and the last one sent is kept (`gripper_command`), with
set_gripper's open/closed sent only when it changes (as RealEnv and robot_io do). A run starts from the gripper's actual
state: reset_gripper takes the last command from the hardware (`gripper_last_command()`, the driver's keys on the robot),
so nothing is re-sent between runs unless the new run commands it (2026-11-10: a new run's first row re-sent "open" and
dropped what the hand held).

dry_run (the real robot only): nothing reaches the arm or the gripper; the arm's joints are taken to be where they
were commanded.

(Moved here from environments/real/host.py's GuardedEnv, 2026-11-10.)
"""

from __future__ import annotations

import dataclasses

import numpy as np

from chefbot.embodiments import Robot
from chefbot.interface.workspace import DEEPER_SLACK_M

# Over the base's plate (within its outline: the embodiment's body), every arm point at least its plate clearance
# above it, the flange above FLANGE_Z_MIN. Beyond the base, a table may be at the plate's height or lower: there only
# the floor (0.44 m below the plate on the real base) bounds it.
FLANGE_Z_MIN = 0.12  # m above the plate, over it
FLOOR_CLEAR_Z = -0.30  # m: every arm point above this anywhere (the floor is at -0.44 on the real base: plate 44 cm up)
OPEN_WIDTH = 0.08  # m: the Franka Hand fully open (libfranka's max width)
# The gripper driver's clamps (onboard/robot_io.py _gripper_command)
GRIP_WIDTH = (0.0, 0.08)
GRIP_SPEED = (0.01, 0.1)
GRIP_FORCE = (0.1, 70.0)


class SafetyStop(RuntimeError):
    """An arm command the robot layer won't send."""


def _clamp(v: float, lo_hi: tuple[float, float]) -> float:
    return min(max(float(v), lo_hi[0]), lo_hi[1])


class CommandGuard:
    """The hardware (an Env: chefbot/host/hardware.py) with every arm command checked, the base locked unless allowed,
    the gripper's commands clamped and remembered, and (dry_run) no actuation at all."""

    def __init__(self, env, robot: Robot, base: bool = False, dry_run: bool = False, flange_z_min: float = FLANGE_Z_MIN,
                 grip_default: tuple[float, float] | None = None):  # fmt: skip
        from chefbot.embodiments.constraints import for_robot
        from chefbot.interface.workspace import BODY, LIMITS, MARGIN

        self.env, self.kin, self.base, self.dry_run, self.flange_z_min = env, robot.kin, base, dry_run, flange_z_min
        self.body = robot.body or BODY
        self.constraints = robot.kin.constraints or for_robot(self.body)
        self.lo, self.hi = LIMITS[:, 0] + MARGIN / 2, LIMITS[:, 1] - MARGIN / 2
        h = robot.raw.get("hand") or {}
        # set_gripper's grasp and open: the robot computer's (onboard/config.yaml gripper), the embodiment's hand says so
        self.grip_default = grip_default or (float(h.get("default_speed_mps", 0.05)), float(h.get("default_force_n", 20.0)))
        self._q = None  # dry run: the arm where it was commanded
        self._last_q = None  # the last joints sent (a step out of a keep-out the arm is in passes the guard)
        self._width = None
        self.reset_gripper()

    def __getattr__(self, name):  # everything not overridden (cameras, halt, close, raw_state, ...) passes through
        return getattr(self.env, name)

    def reset_gripper(self) -> None:
        """A run's start: the gripper's last command is the one the hardware reports (`gripper_last_command()`: on the
        robot the driver's keys, whoever sent it; a grasp counts as closed, a move as open), so the run's rows send
        nothing until their column disagrees with it. A hardware that doesn't say: unknown, and the next open/closed is
        sent whatever it is."""
        self._row_closed: bool | None = None  # the last control row's gripper column (open / closed)
        cmd = None
        last = getattr(self.env, "gripper_last_command", None)
        if last is not None:
            try:
                cmd = last()
            except Exception:  # noqa: BLE001  (the link: unknown, as before)
                cmd = None
        if not isinstance(cmd, dict) or cmd.get("kind") not in ("move", "grasp"):
            cmd = None
        self._closed: bool | None = None if cmd is None else cmd["kind"] == "grasp"
        self.gripper_command: dict | None = None if cmd is None else dict(cmd)  # the last gripper command, as chefbot-v1's proprio says it

    def get_state(self):
        s = self.env.get_state()
        if not self.dry_run:
            return s
        if self._q is None:
            self._q = np.asarray(s.arm_q, dtype=float).copy()
        return dataclasses.replace(s, arm_q=self._q.copy(), arm_qd=np.zeros_like(self._q),
                                   gripper_width=s.gripper_width if self._width is None else self._width)  # fmt: skip

    # -- the arm's checks ------------------------------------------------------------------------------------------

    def check(self, q) -> None:
        from chefbot.interface.workspace import arm_points

        q = np.asarray(q, dtype=float)
        if np.any(q < self.lo) or np.any(q > self.hi):
            raise SafetyStop(f"joints outside their limits: {np.degrees(q).round(1).tolist()}")
        body = self.body
        why = self.violation(q)
        if why:
            c = self.clearance(q)
            ref = self._last_q if self._last_q is not None else np.asarray(self.get_state().arm_q, dtype=float)
            if c < self.clearance(ref) - 1e-5:  # in, and deeper: stop (moving out is let be)
                raise SafetyStop(f"the arm would go into {why}")
        pts = arm_points(q, body.hand_m)[2:]
        if pts[:, 2].min() < FLOOR_CLEAR_Z:
            raise SafetyStop(f"the arm would go down to {pts[:, 2].min():.2f} m, near the floor")
        self._check_self(q)
        F = self.kin.flange_pose(q)
        if body.over_plate(F[:3, 3])[0] and F[2, 3] < self.flange_z_min:
            raise SafetyStop(f"the flange would go to {F[2, 3]:.3f} m over the base, below its floor of {self.flange_z_min} m (arm base frame)")

    def self_distance(self, q):
        """(least distance between the arm's checked capsule pairs, (link a, link b)) at joints q; None without the FR3."""
        import mujoco

        from chefbot.embodiments.self_collision import SelfCollision

        if not hasattr(self, "_sc"):
            m = self.kin.ik.model
            ok = "fr3_link7" in {m.body(b).name for b in range(m.nbody)}
            self._sc = (SelfCollision(m), mujoco.MjData(m)) if ok else None
        if self._sc is None:
            return None
        sc, d = self._sc
        d.qpos[: len(q)] = q
        mujoco.mj_kinematics(sc.model, d)
        dist, pair, _, _ = sc.closest(d)
        return dist, pair

    def _check_self(self, q) -> None:
        from chefbot.embodiments.self_collision import GUARD_M

        got = self.self_distance(q)
        if got is None or got[0] >= GUARD_M:
            return
        ref = self._last_q if self._last_q is not None else np.asarray(self.get_state().arm_q, dtype=float)
        before = self.self_distance(ref)
        if before is not None and got[0] >= before[0] - 1e-5:
            return  # already that near, moving apart (or holding): let be
        raise SafetyStop(f"arm self-collision ({got[1][0]}, {got[1][1]} d={got[0]:.3f} m)")

    def violation(self, q) -> str | None:
        """The first of the arm's constraints (embodiments/constraints.py, the same the solvers avoid) joints q
        violate, said, or None."""
        from chefbot.embodiments.constraints import KeepOut
        from chefbot.interface.workspace import arm_points

        pts = arm_points(np.asarray(q, dtype=float), self.body.hand_m)
        for c in self.constraints:
            d, _ = c.clearance(pts)
            if (d < 0).any():
                what = f"the keep-out of the {c.nearest_part(pts)}" if isinstance(c, KeepOut) else c.name
                return f"{what} ({-d.min() * 100:.1f} cm in)"
        return None

    def clearance(self, q) -> float:
        """The arm's least clearance (m; negative: in) from its constraints at joints q."""
        from chefbot.embodiments.constraints import nearest
        from chefbot.interface.workspace import arm_points

        return float(nearest(self.constraints, arm_points(np.asarray(q, dtype=float), self.body.hand_m))[0].min())

    def path_clear(self, q0, q1, step: float = 0.02) -> bool:
        """The joint-space line q0 -> q1 clear of the constraints all the way (from a start inside one: never further
        in, as the solvers move)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        k = max(1, int(np.ceil(np.abs(q1 - q0).max() / step)))
        floor = min(0.0, self.clearance(q0))
        for t in np.linspace(0, 1, k + 1)[1:]:
            c = self.clearance(q0 + (q1 - q0) * t)
            if c < (floor - DEEPER_SLACK_M if floor < 0 else 0.0):  # the slack only for an arm already inside
                return False
            floor = max(floor, min(0.0, c))
        return True

    # -- commands --------------------------------------------------------------------------------------------------

    def set_arm_joint_targets(self, q) -> None:
        self.check(q)
        self._last_q = np.asarray(q, dtype=float).copy()
        if self.dry_run:
            self._q = np.asarray(q, dtype=float).copy()
            return
        self.env.set_arm_joint_targets(q)

    def set_arm_pose_target(self, flange_pose) -> bool:
        raise SafetyStop("the robot layer commands the arm by joints only (each one checked)")

    def set_base_target(self, pose, max_vel) -> bool:
        if self.base and not self.dry_run:
            return self.env.set_base_target(pose, max_vel)
        return True  # held (the base doesn't move): the controller needn't drive it either

    def set_base_velocity(self, vx, vy, vyaw, frame: str = "world") -> None:
        if self.base and not self.dry_run:
            self.env.set_base_velocity(vx, vy, vyaw, frame)

    def set_gripper(self, closed) -> None:
        """A control row's gripper column: open (a move to the full width) or closed (a grasp) at the robot's default
        speed and force (RealEnv.set_gripper, robot_io.gripper). Sent only when the column changes from the previous
        row's AND disagrees with the gripper's current command: the real host re-applies its last row every tick, so a
        column that merely stays as it was must never undo an explicit gripper_move / gripper_grasp (2026-11-10: a
        closed row re-grasped at 20 N right after a move to 25 mm)."""
        closed = float(closed) >= 0.5
        changed = closed != self._row_closed
        self._row_closed = closed
        if not changed or closed == self._closed:
            return
        self._closed = closed
        speed, force = self.grip_default
        if closed:
            self.gripper_command = {"kind": "grasp", "speed_mps": _clamp(speed, GRIP_SPEED), "force_n": _clamp(force, GRIP_FORCE)}
        else:
            self.gripper_command = {"kind": "move", "width_m": OPEN_WIDTH, "speed_mps": _clamp(speed, GRIP_SPEED)}
        if self.dry_run:
            self._width = 0.0 if closed else OPEN_WIDTH
            return
        self.env.set_gripper(closed)

    def gripper_move(self, width: float, speed: float) -> None:
        width, speed = _clamp(width, GRIP_WIDTH), _clamp(speed, GRIP_SPEED)
        self._closed, self.gripper_command = False, {"kind": "move", "width_m": width, "speed_mps": speed}
        if self.dry_run:
            self._width = width
            return
        self.env.gripper_move(width, speed)

    def gripper_grasp(self, speed: float, force: float) -> None:
        speed, force = _clamp(speed, GRIP_SPEED), _clamp(force, GRIP_FORCE)
        self._closed, self.gripper_command = True, {"kind": "grasp", "speed_mps": speed, "force_n": force}
        if self.dry_run:
            self._width = 0.0
            return
        self.env.gripper_grasp(speed, force)
