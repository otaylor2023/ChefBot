"""Action handles (tick-v1) on the FR3: non-blocking, cancellable, replaceable targets, one per resource, which the
world turns into one chefbot-v1 control step every 15 Hz tick, through the robot layer like any skill's rows.

    a = actions.start("base", [x, y, yaw])                         # the root in odom
    actions.start("arm", [x, y, z, qw, qx, qy, qz], frame="root")  # the flange; or frame="odom"; or "joints", [q1 .. q7]
    actions.start("gripper", {"kind": "move", "width_m": 0.08, "speed_mps": 0.05})   # the Franka Hand's move ...
    actions.start("gripper", {"kind": "grasp", "force_n": 20, "speed_mps": 0.05})    # ... or grasp (sent once)
    actions.replace(a, [x2, y2, yaw2])                             # a new target, no stop
    actions.cancel(a)                                              # hold

How a step is composed (chefbot-v1's modes, the whole-body controller's): an arm action in "odom" is a "whole" row
(its flange, the base's target); in "root" an "arm" row (the flange rides with the base); in "joints" a "joints" row;
a base action alone a "base" row (the arm holds its joints). An arm action in "root" or "joints" while a base action
runs: the base drives to the base action's target meanwhile (the controller's held base target). The gripper column
of every row is what the hand was last told (1 after a grasp, 0 after a move), so a row never sends the hand a new
command: only a gripper action does.

Statuses: running, succeeded (reached; "settled": the arm stopped just short of its target), failed ("timeout",
"blocked": no progress for ARM_STALL_S / BASE_STALL_S, "halted": the robot layer refused a command and holds, "offline":
the robot dropped off), cancelled ("cancelled", "superseded" by a new action on the same resource, or why the runtime
took the robot back). A resource no action drives holds. An action ending other than by reaching its target holds its
resource where it is now: the arm its measured joints, the base its pose now (the base driver brakes to it).

The safety floor is the robot layer's, below this (chefbot/host: speed caps, joint limits, the body's keep-out,
SafetyStop and the hold on a fault). These handles add no safety of their own.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

RESOURCES = ("base", "arm", "gripper")
ARM_FRAMES = ("odom", "root", "joints")
N_JOINTS = 7
BASE_TOL_M, BASE_TOL_RAD, BASE_STILL_M = 0.02, 0.03, 0.002  # reached: within these, and moved less than STILL in a step
ARM_TOL_M, ARM_TOL_RAD, JOINT_TOL_RAD = 0.005, 0.05, 0.01
ARM_STALL_S, ARM_PROGRESS_M, ARM_PROGRESS_RAD = 1.5, 0.003, 0.01
BASE_STALL_S, BASE_PROGRESS_M, BASE_PROGRESS_RAD = 2.0, 0.01, 0.03
ARM_SETTLE_M, JOINT_SETTLE_RAD = 0.02, 0.05  # an arm that stops this close has settled there (its controller's sag): reached
GRIPPER_SETTLE_S, GRIPPER_STILL_M = 0.3, 0.0005  # the hand is done when its width holds still this long


@dataclass
class Action:
    id: int
    resource: str
    target: object
    frame: str | None
    t_start: float
    timeout_s: float | None
    owner: object = None
    status: str = "running"
    reason: str | None = None
    t_end: float | None = None
    progress: list = field(default_factory=list)
    last_error: float | None = None
    sent: bool = False  # a gripper action's command has gone to the hand

    def info(self) -> dict:
        return {"id": self.id, "resource": self.resource, "status": self.status, "reason": self.reason,
                "error": None if self.last_error is None else round(self.last_error, 4)}  # fmt: skip


def _pose_matrix(v) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    w, x, y, z = np.asarray(v[3:7], dtype=float) / np.linalg.norm(v[3:7])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), v[:3]
    return T


def _planar(x: float, y: float, yaw: float) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:2, 3] = [x, y]
    return T


class Actions:
    """The world's running actions. Not thread-safe by itself: the world calls it under its lock."""

    def __init__(self, host):
        self.host = host
        self.ids = itertools.count(1)
        self.all: dict[int, Action] = {}
        self.active: dict[str, Action] = {}
        self.engaged = False  # an action has run since the last blocking act: the world steps the composed rows
        self._arm_hold: list | None = None  # joints the arm holds after an action ended early
        self._base_hold: list | None = None  # where the base holds after a base action ended
        self.ended: list[Action] = []  # ended since the world last collected them (their owners' events)

    # -- what programs do -------------------------------------------------------------

    def start(self, resource: str, target, t: float, frame: str | None = None, timeout_s: float | None = None, owner=None) -> Action:
        target = self._check(resource, target, frame)
        if resource in self.active:
            self._end(self.active[resource], "cancelled", "superseded", t)
        a = Action(next(self.ids), resource, target, frame, t, None if timeout_s is None else float(timeout_s), owner)
        self.all[a.id] = a
        self.active[resource] = a
        self.engaged = True
        if resource == "arm":
            self._arm_hold = None
        if resource == "base":
            self._base_hold = None
        if resource == "gripper":
            self._send_gripper(a)
        return a

    def replace(self, aid: int, target, t: float, frame: str | None = None) -> Action:
        a = self._get(aid)
        if a.status != "running":
            raise ValueError(f"action {aid} has ended ({a.status}): start a new one")
        frame = frame or a.frame
        a.target, a.frame = self._check(a.resource, target, frame), frame
        a.progress, a.t_start = [], t
        if a.resource == "gripper":
            self._send_gripper(a)
        return a

    def cancel(self, aid: int, t: float, reason: str = "cancelled") -> Action:
        a = self._get(aid)
        if a.status == "running":
            self._end(a, "cancelled", reason, t)
        return a

    def cancel_all(self, t: float, reason: str, status: str = "cancelled") -> None:
        for a in list(self.active.values()):
            self._end(a, status, reason, t)

    def disengage(self) -> None:
        """A blocking act takes over (its rows say everything): no composed rows until the next action."""
        self.engaged, self._arm_hold, self._base_hold = False, None, None

    # -- what the world does each step ------------------------------------------------------

    def command(self) -> tuple[list[float], str]:
        """This step's chefbot-v1 row and mode."""
        p = self.host.proprio()
        grip = 1.0 if p.get("gripper_closed_cmd") else 0.0
        base = self.active.get("base")
        base_target = list(base.target) if base is not None else self._base_hold
        arm = self.active.get("arm")
        if arm is not None:
            if arm.frame == "odom":
                return [*arm.target, grip, *(base_target or p["base_pose_odom"])], "whole"
            if base_target is not None:
                self._hold_base_at(base_target)
            if arm.frame == "root":
                return [*arm.target, grip], "arm"
            return [*arm.target, grip], "joints"
        if self._arm_hold is not None:
            if base_target is not None:
                self._hold_base_at(base_target)
            return [*self._arm_hold, grip], "joints"
        if base_target is not None:
            return list(base_target), "base"
        return [*p["arm_q"], grip], "joints"

    def _hold_base_at(self, xyyaw) -> None:
        """The base drives to `xyyaw` while the arm steps alone ("arm" and "joints" rows hold the controller's last
        base target)."""
        ctl = getattr(self.host, "ctl", None)
        if ctl is not None and hasattr(ctl, "_base_hold"):
            ctl._base_hold = tuple(float(v) for v in xyyaw)

    def update(self, rec: dict | None, t: float) -> None:
        """After the step: which running actions have ended (reached, timed out, stalled)."""
        if not self.active:
            return
        p = self.host.proprio()
        for res, a in list(self.active.items()):
            if a.timeout_s is not None and t - a.t_start > a.timeout_s:
                self._end(a, "failed", "timeout", t)
                continue
            if res == "base":
                x, y, yaw = a.target
                bx, by, byaw = p["base_pose_odom"]
                err, rot = math.hypot(x - bx, y - by), abs(math.remainder(yaw - byaw, 2 * math.pi))
                a.last_error = err
                moved = math.hypot(*(np.subtract(a.progress[-1][1][:2], (bx, by)))) if a.progress else 1.0
                if err < BASE_TOL_M and rot < BASE_TOL_RAD and moved < BASE_STILL_M:
                    self._end(a, "succeeded", None, t)
                elif self._stalled(a, t, err + 0.3 * rot, BASE_STALL_S, BASE_PROGRESS_M, sample=(bx, by, byaw)):
                    self._end(a, "failed", "blocked", t)
            elif res == "arm":
                if a.frame == "joints":
                    err = float(np.abs(np.subtract(a.target, p["arm_q"])).max())
                    done, close, prog = err < JOINT_TOL_RAD, err < JOINT_SETTLE_RAD, ARM_PROGRESS_RAD
                else:
                    F = np.array(p["flange_pose_odom"])
                    if a.frame == "root":  # the host's proprio is in odom: the flange in the root frame
                        F = np.linalg.inv(_planar(*p["base_pose_odom"])) @ F
                    T = _pose_matrix(a.target)
                    pe = float(np.linalg.norm(T[:3, 3] - F[:3, 3]))
                    from scipy.spatial.transform import Rotation

                    re = float(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ F[:3, :3].T).as_rotvec()))
                    err, done, prog = pe + 0.1 * re, pe < ARM_TOL_M and re < ARM_TOL_RAD, ARM_PROGRESS_M
                    close = pe < ARM_SETTLE_M and re < 2 * ARM_TOL_RAD
                a.last_error = err
                if done:
                    self._end(a, "succeeded", None, t)
                elif self._stalled(a, t, err, ARM_STALL_S, prog):
                    self._end(a, "succeeded", "settled", t) if close else self._end(a, "failed", "blocked", t)
            elif res == "gripper":
                w = float(p["gripper_width_m"])
                a.progress.append((t, w))
                still = [v for ts, v in a.progress if t - ts <= GRIPPER_SETTLE_S]
                a.last_error = w
                if t - a.t_start >= GRIPPER_SETTLE_S and len(still) > 1 and max(still) - min(still) < GRIPPER_STILL_M:
                    self._end(a, "succeeded", None, t)

    def collect_ended(self) -> list[Action]:
        out, self.ended = self.ended, []
        return out

    # -- internals ----------------------------------------------------------------------

    def _send_gripper(self, a: Action) -> None:
        g = a.target
        if g["kind"] == "move":
            self.host.gripper_move(g["width_m"], g["speed_mps"])
        else:
            self.host.gripper_grasp(g["speed_mps"], g["force_n"])
        a.sent, a.progress = True, []

    def _get(self, aid: int) -> Action:
        a = self.all.get(int(aid))
        if a is None:
            raise ValueError(f"no action {aid}")
        return a

    def _check(self, resource: str, target, frame: str | None):
        if resource not in RESOURCES:
            raise ValueError(f"resource must be one of {RESOURCES}, not {resource!r}")
        if resource == "gripper":
            if not isinstance(target, dict) or target.get("kind") not in ("move", "grasp"):
                raise ValueError('a gripper target is {"kind": "move", "width_m", "speed_mps"} or {"kind": "grasp", "force_n", "speed_mps"}')
            g = {"kind": target["kind"], "speed_mps": float(target.get("speed_mps", 0.05))}
            if g["kind"] == "move":
                g["width_m"] = float(target.get("width_m", 0.08))
            else:
                g["force_n"] = float(target.get("force_n", 20.0))
            if not all(math.isfinite(v) for v in g.values() if isinstance(v, float)):
                raise ValueError("the gripper's numbers must be finite")
            return g
        v = [float(x) for x in np.atleast_1d(np.asarray(target, dtype=float)).ravel()]
        if not all(math.isfinite(x) for x in v):
            raise ValueError("the target must be finite")
        if resource == "base" and len(v) != 3:
            raise ValueError("a base target is [x, y, yaw] (the root in odom)")
        if resource == "arm":
            if frame not in ARM_FRAMES:
                raise ValueError(f"an arm target's frame is one of {ARM_FRAMES}")
            want = N_JOINTS if frame == "joints" else 7
            if len(v) != want:
                raise ValueError(f"an arm target in {frame} is {want} numbers")
        return v

    def _stalled(self, a: Action, t: float, err: float, window_s: float, progress: float, sample=None) -> bool:
        """No `progress` of error reduction over the last `window_s` (and the action has run that long)."""
        a.progress.append((t, sample if sample is not None else err, err))
        a.progress = [s for s in a.progress if t - s[0] <= window_s + 0.5]
        old = [s[2] for s in a.progress if t - s[0] >= window_s]
        return bool(old) and t - a.t_start >= window_s and old[-1] - err < progress

    def _end(self, a: Action, status: str, reason: str | None, t: float) -> None:
        a.status, a.reason, a.t_end = status, reason, t
        if self.active.get(a.resource) is a:
            del self.active[a.resource]
        try:
            p = self.host.proprio()
        except Exception:  # noqa: BLE001  (the robot offline: nothing to hold to)
            p = None
        if status != "succeeded" and p is not None:  # it holds where it is now, not at its target
            if a.resource == "base":
                self._base_hold = list(p["base_pose_odom"])
            elif a.resource == "arm":
                self._arm_hold = [float(q) for q in p["arm_q"]]
        elif a.resource == "base":
            self._base_hold = list(a.target)
        self.ended.append(a)
