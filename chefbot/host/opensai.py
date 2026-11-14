"""OpenSai's joint controller as ChefBot configures it (onboard/bringup/chefbot_fr3.xml, joint_controller), for a
simulator's arm: what the real FR3 does with the joint goals the robot layer sends it (robot_io.arm_joints writes
joint_task::goal_position, goal velocity zero).

The joint task runs a jerk-limited online trajectory generator (Ruckig, the one OpenSai's OTG wraps) from where its
trajectory is to the goal, at the config's maxVelocity / maxAcceleration / maxJerk per joint (0.5 rad/s on joints 1-4:
the arm's joint speed cap, interface/limits.py arm_joint_cap), and the torque is an impedance on that trajectory plus
its inertial feed-forward (sai-primitives JointTask::computeTorques, IMPEDANCE, which is what useDynamicDecoupling
false gives: tau = M(q) qdd_d + kp (q_d - q) + kv (qd_d - qd), the impedance per joint in N m/rad, kp 300 x4, 120, 80,
30; kv 25 x4, 12, 10, 5, and M the arm's true mass matrix: only the impedance part is left undecoupled). Gravity is the
Franka's own (with the configured load): a simulator gives the arm gravity compensation. OpenSai re-initializes the
trajectory to the arm's state when the controller starts (reset). A Ruckig error is not an exception there
(OTG_joints::update): it warns, keeps the last output and restarts the trajectory from rest (velocity and acceleration
zero); so here.

    jc = JointController(dt=0.002)         # one OpenSai cycle per physics step (OpenSai: 1 kHz)
    jc.reset(q)                            # the controller started with the arm at q
    jc.set_goal(q_goal)                    # a joint goal (the latest wins)
    q_d, qd_d = jc.update()                # one cycle: the trajectory's next point (jc.qdd_d its acceleration)
    tau = jc.torque(q, qd, M)              # ... and the joint task's torque on it (M: the arm's mass matrix, or a
                                           # function v -> M v; None: no feed-forward)

Then the arm driver's limits (chefbot/host/franka.py: joint-limit braking, saturation) before the arm gets it.
Not modelled: the Redis round trip (a few ms), friction.

This is an emulation for simulators only: nothing on the robot imports it (OpenSai runs there).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

OPENSAI_CONFIG = Path(__file__).resolve().parents[1] / "onboard" / "bringup" / "chefbot_fr3.xml"


def joint_controller_config(path: Path = OPENSAI_CONFIG, name: str = "joint_controller") -> dict:
    """The controller's joint task settings: {kp, kv, max_velocity, max_acceleration, max_jerk, otg} (arrays per joint)."""
    text = Path(path).read_text()  # not one XML document (several top-level elements): by pattern
    block = re.search(rf'<controller name="{name}">(.*?)</controller>', text, re.S)
    if block is None:
        raise ValueError(f"no controller {name!r} in {path}")
    b = block.group(1)

    def attr(tag: str, key: str):
        m = re.search(rf"<{tag}\b[^>]*\b{key}=\"([^\"]+)\"", b, re.S)
        return None if m is None else np.array([float(v) for v in m.group(1).split()])

    otg = re.search(r'<otg[^>]*type="([^"]+)"', b).group(1)
    cfg = {"kp": attr("gains", "kp"), "kv": attr("gains", "kv"), "otg": otg}
    if otg != "disabled":
        cfg.update(max_velocity=attr("otg", "maxVelocity"), max_acceleration=attr("otg", "maxAcceleration"),
                   max_jerk=attr("otg", "maxJerk"))  # fmt: skip
    return cfg


class JointController:
    def __init__(self, dt: float, config: dict | None = None):
        from ruckig import InputParameter, OutputParameter, Ruckig

        self.cfg = config or joint_controller_config()
        self.kp, self.kv = np.asarray(self.cfg["kp"], float), np.asarray(self.cfg["kv"], float)
        self.n, self.dt = len(self.kp), float(dt)
        self.otg = Ruckig(self.n, self.dt)
        self.inp, self.out = InputParameter(self.n), OutputParameter(self.n)
        self.inp.max_velocity = list(self.cfg["max_velocity"])
        self.inp.max_acceleration = list(self.cfg["max_acceleration"])
        if self.cfg.get("max_jerk") is not None and self.cfg["otg"] == "jerk":
            self.inp.max_jerk = list(self.cfg["max_jerk"])
        else:  # an acceleration-limited OTG: Ruckig with no jerk limit
            self.inp.max_jerk = [float("inf")] * self.n
        self.reset(np.zeros(self.n))

    def reset(self, q) -> None:
        q = [float(v) for v in np.asarray(q, float)]
        self.inp.current_position, self.inp.current_velocity, self.inp.current_acceleration = q, [0.0] * self.n, [0.0] * self.n
        self.inp.target_position, self.inp.target_velocity, self.inp.target_acceleration = q, [0.0] * self.n, [0.0] * self.n
        self.q_d, self.qd_d, self.qdd_d = np.array(q), np.zeros(self.n), np.zeros(self.n)
        self.goal = np.array(q)
        self.errors = 0  # Ruckig errors so far (each warned, as OpenSai prints them)

    def set_goal(self, q) -> None:
        self.goal = np.asarray(q, float).copy()
        self.inp.target_position = [float(v) for v in self.goal]

    def update(self) -> tuple[np.ndarray, np.ndarray]:
        from ruckig import Result

        try:
            r = self.otg.update(self.inp, self.out)
        except Exception as e:  # noqa: BLE001  ruckig's Python binding throws (RuckigError) where OpenSai's C++ Ruckig returns an error
            r = f"{type(e).__name__}: {str(e).strip()}"
        if r in (Result.Working, Result.Finished):
            self.out.pass_to_input(self.inp)
            self.q_d, self.qd_d = np.array(self.out.new_position), np.array(self.out.new_velocity)
            self.qdd_d = np.array(self.out.new_acceleration)
        else:  # OTG_joints::update: warn, keep the previous output, restart from rest where the trajectory is
            import warnings

            self.errors += 1
            warnings.warn(f"OpenSai's OTG (Ruckig) failed: {r} (goal {self.goal.round(3).tolist()}): trajectory velocity "
                          "and acceleration reset to 0", RuntimeWarning, stacklevel=2)  # fmt: skip
            self.inp.current_velocity, self.inp.current_acceleration = [0.0] * self.n, [0.0] * self.n
        return self.q_d, self.qd_d

    def torque(self, q, qd, M=None) -> np.ndarray:
        """The joint task's torque (gravity aside): M qdd_d + kp (q_d - q) + kv (qd_d - qd). M: the arm's mass matrix
        (n x n) or a function v -> M v; None: the impedance alone."""
        tau = self.kp * (self.q_d - np.asarray(q, float)) + self.kv * (self.qd_d - np.asarray(qd, float))
        if M is not None:
            tau = tau + (M(self.qdd_d) if callable(M) else np.asarray(M, float) @ self.qdd_d)
        return tau
