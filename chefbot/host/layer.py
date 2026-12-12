"""The robot layer: ChefBot's robot software between an episode host (what a chefbot-v1 skill talks to) and the
hardware, one copy for the real robot and every simulator.

    layer = RobotLayer(hardware, robot, speed, base=True, base_guard=robot.base_guard())
    layer.reset()                          # odom fixed where the robot is now; no fault
    rec = layer.control_step(row, mode)    # one 15 Hz step of the whole-body controller toward `row`
    layer.idle_step()                      # one step's time with nothing new sent (a halted robot holding)
    layer.proprio(step), layer.hold_row(), layer.gripper_move(w, v), layer.gripper_grasp(v, f)

What it is, whatever the hardware: the whole-body controller (embodiments/wholebody.py: IK every 50 ms tick, joint
targets to the arm, base targets to the base driver), the speed profile (Robot.speed: refused over the base's cap), the
base's stops (the embodiment's BaseGuard: localization, map, stop model) when the base may move, and the command
guard (chefbot/host/guard.py: joint limits, the body's keep-out, plate clearance, flange floor, floor, joints only,
the gripper's clamps). A failed check, a lost driver or a base stop is a fault: the arm is held where it is
(its measured joints sent as its target), the base told to hold, and every later control step refused with
RobotFault ("robot halted: ...", which the episode returns to the skill as the error of its act call) until reset.
Gripper commands still go through (as on the robot).

The hardware is an Env (chefbot/host/hardware.py): the real robot's RealEnv over the onboard server, or a simulator's
backend that emulates the drivers below the same calls (OpenSai's joint controller: chefbot/host/opensai.py; the hb1
base driver: chefbot/host/hb1.py; the Franka Hand's driver). The clock is the hardware's: wait_for_next_tick sleeps
on the robot and steps physics in a simulator, so a stepped simulator runs as fast as it can.
"""

from __future__ import annotations

import numpy as np

from chefbot.embodiments import Robot, Speed
from chefbot.embodiments.wholebody import WholeBodyController, quat_wxyz
from chefbot.host.guard import FLANGE_Z_MIN, OPEN_WIDTH, CommandGuard, SafetyStop  # noqa: F401  (re-exported)

# How the base may move: "hold" (it doesn't: an arm-only run), "mocap" (the controller drives it, stopped whenever mocap is
# lost; with a map, kept off it: our kitchen), "odometry" (on wheel odometry alone, no map, the base's speed held to
# limits.ODOMETRY_BASE_PROFILE: a house). docs/robot_layer.md says what each guards.
BASE_MODES = ("hold", "mocap", "odometry")
TICK_S = 0.05  # the controller's tick (IK and commands): the real robot's and every simulator's
ARM_FROZEN_S = 0.5  # the arm's joints unchanged this long (the onboard server's arm_frozen_s): its driver is gone


class RobotFault(RuntimeError):
    """The robot is halted (a SafetyStop, a lost driver, a base stop): no more control steps until reset."""


class RobotLayer:
    def __init__(self, hardware, robot: Robot, speed: Speed, *, base="hold", base_map=None, base_guard=None,
                 flange_z_min: float = FLANGE_Z_MIN, dry_run: bool = False, on_tick=None, tick_s: float = TICK_S,
                 log=print):  # fmt: skip
        """hardware: the Env underneath. base: a BASE_MODES entry (True: mocap, False: hold); held, its targets are
        swallowed. base_map: a map folder the mocap mode keeps the base off. base_guard: the base's stops (default the
        embodiment's for the mode; none while holding or in a dry run). dry_run: nothing reaches the arm or the
        gripper (the real robot's dry run)."""
        base = {True: "mocap", False: "hold", None: "hold"}.get(base, base)
        if base not in BASE_MODES:
            raise ValueError(f"base mode {base!r}: one of {', '.join(BASE_MODES)}")
        if base == "odometry":
            from chefbot.interface.limits import odometry_base_check

            odometry_base_check(speed.base_max_vel)
        if base_guard is None and base != "hold" and not dry_run:
            base_guard = robot.base_guard(base_map, localization=base)
        self.base_mode = base
        self.hw, self.robot, self.speed, self.log, self.dry_run = hardware, robot, speed, log, dry_run
        self.env = CommandGuard(hardware, robot, base=base != "hold", dry_run=dry_run, flange_z_min=flange_z_min)
        self.ctl = WholeBodyController(self.env, robot, speed, tick_s=tick_s, on_tick=on_tick, guard=base_guard)
        self.hz = self.ctl.hz
        self.fault: BaseException | None = None

    # -- the episode -----------------------------------------------------------------------------------------------

    def reset(self) -> None:
        """Odom is where the robot root is now, the step clock starts now, no fault, the gripper's last command the one
        the hardware reports (CommandGuard.reset_gripper: nothing re-sent unless the run commands it)."""
        self.ctl.reset()
        self.env.reset_gripper()
        self.fault = None

    def check_live(self) -> None:
        """SafetyStop if the arm driver isn't publishing (its last joints stay in Redis, frozen: commands go nowhere)."""
        frozen = self._arm_frozen_s()
        if frozen is not None and frozen > ARM_FROZEN_S:
            raise SafetyStop(f"the arm driver isn't publishing (the joints frozen {frozen:.1f} s): is it running, the arm unlocked?")

    def _arm_frozen_s(self) -> float | None:
        f = getattr(self.hw, "arm_frozen_s", None)
        if f is not None:
            return f()
        raw = getattr(self.hw, "raw_state", None)
        return (raw() or {}).get("arm_frozen_s") if raw is not None else None

    def control_step(self, row, mode: str = "whole") -> dict:
        """One control step toward `row`; a fault holds the robot and raises RobotFault (so does any step after one)."""
        if self.fault is not None:
            raise RobotFault(f"robot halted: {self.fault}")
        try:
            self.check_live()
            return self.ctl.step(row, mode)
        except Exception as e:  # noqa: BLE001  (a SafetyStop, a base stop, the link down, the server's halt)
            self.fault = e
            self.log(f"[robot] stopped: {type(e).__name__}: {e}; holding")
            self.hold()
            raise RobotFault(f"robot halted: {e}") from e

    def idle_step(self) -> None:
        """One control step's time with nothing new sent (the hardware holding its last commands)."""
        t_end = float(self.hw.get_state().time) + 1.0 / self.hz
        while float(self.hw.get_state().time) < t_end - 1e-6:
            self.hw.wait_for_next_tick(self.ctl.tick_s)
            if self.ctl.on_tick:
                self.ctl.on_tick()

    def hold(self) -> None:
        """The arm held where it is (its measured joints as its target: not checked, it is there already), the base
        told to hold."""
        try:
            q = self.hw.get_state().arm_q
            if not self.dry_run and q is not None:
                self.hw.set_arm_joint_targets(np.asarray(q, dtype=float))
            self.env.set_base_velocity(0.0, 0.0, 0.0)
        except Exception as e:  # noqa: BLE001
            self.log(f"[robot] hold: {type(e).__name__}: {e}")

    # -- the gripper -----------------------------------------------------------------------------------------------

    def gripper_move(self, width: float, speed: float) -> None:
        self.env.gripper_move(width, speed)

    def gripper_grasp(self, speed: float, force: float) -> None:
        self.env.gripper_grasp(speed, force)

    # -- what the skill sees ---------------------------------------------------------------------------------------

    def proprio(self, step: int) -> dict:
        """chefbot-v1's proprio, `step` control steps into the episode."""
        s = self.env.get_state()
        F = self.ctl.flange_in_odom(s.arm_q)
        q_cmd = self.ctl.q_cmd
        cmd = self.env.gripper_command
        status = getattr(self.env, "gripper_status", None)
        return {"gripper_status": status() if callable(status) else None,"step": step, "sim_time_s": step / self.hz, "flange_pose_odom": F.tolist(),
                "linear_step_limit_m": self.speed.arm_lin / self.hz,
                "joint_step_limit_rad": self.speed.joint / self.hz, "angular_step_limit_rad": self.speed.arm_ang / self.hz,
                "base_pose_odom": list(self.ctl.base_in_odom()), "gripper_command": None if cmd is None else dict(cmd),
                "gripper_closed_cmd": bool(cmd is not None and cmd["kind"] == "grasp"),
                "gripper_closure": float(np.clip(1.0 - s.gripper_width / OPEN_WIDTH, 0.0, 1.0)), "gripper_width_m": float(s.gripper_width),
                "arm_q": [float(v) for v in s.arm_q], "arm_q_cmd": None if q_cmd is None else [float(v) for v in q_cmd],
                "base_in_contact": False, **self._wrench(s)}  # fmt: skip  (the real base senses no contact)

    def _wrench(self, s) -> dict:
        """The external wrench ON the end effector (what the world pushes it with), where the hardware estimates one (the real FR3: Franka's own, from its
        joint torque sensors, a few N at slow speeds; it reads a few N at rest: take a baseline before using it). As the
        arm base frame has it, and turned into odometry (the frame of flange_pose_odom). Force first, then torque."""
        w = getattr(s, "ee_wrench", None)
        if w is None:
            return {"ee_wrench_root": None, "ee_wrench_odom": None}
        # The sign: on the FR3 Franka's O_F_ext_hat_K is the wrench the hand exerts, not the one on it (tested
        # 2026-11-18: pushing the hand toward the fridge, +x, read fx -10 N; pulling it back read +5..+12 N): negated here
        w = -np.asarray(w, dtype=float)
        R = (np.linalg.inv(self.ctl.odom) @ self.ctl.root())[:3, :3]
        return {"ee_wrench_root": [float(v) for v in w], "ee_wrench_odom": [float(v) for v in (*(R @ w[:3]), *(R @ w[3:6]))]}

    def hold_row(self) -> list[float]:
        """The current pose as a target: what the robot holds before the skill's first command."""
        p = self.proprio(0)
        F = np.array(p["flange_pose_odom"])
        return [*F[:3, 3].tolist(), *quat_wxyz(F[:3, :3]), 1.0 if p["gripper_closed_cmd"] else 0.0, *p["base_pose_odom"]]

    def cam_to_root(self, cam_to_odometry: np.ndarray, base_pose) -> np.ndarray:
        """A camera's pose in the robot root's frame, from its pose in the hardware's odometry and the base pose there."""
        return np.linalg.inv(self.robot.kin.root_in_world(base_pose)) @ np.asarray(cam_to_odometry, dtype=float)
