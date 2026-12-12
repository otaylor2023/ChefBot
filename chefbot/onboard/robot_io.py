"""The robot's drivers through Redis: one state read, and the commands the server passes on.

State is one MGET per read. Commands that repeat (the gripper, which controller is active, the
base speed scale) are written only when they change: the local Redis has been swamped before by
drivers and clients writing every tick.
"""

from __future__ import annotations

import json
import time

import numpy as np

from chefbot.onboard import keys as K
from chefbot.onboard.frames import BaseFrames
from chefbot.onboard.mocap import Freshness, MocapFreshness

_STATE_KEYS = (
    K.JOINT_POSITIONS, K.JOINT_VELOCITIES, K.GRIPPER_CURRENT_WIDTH, K.GRIPPER_GRASP_SUCCESS, K.GRIPPER_READY, K.GRIPPER_ERROR,
    K.GRIPPER_BUSY, K.GRIPPER_RESULT, K.GRIPPER_HOMED,
    K.GRIPPER_MAX_WIDTH, K.BASE_POSE, K.BASE_VELOCITY, K.MOCAP_POSITION, K.MOCAP_ORIENTATION, K.MOCAP_VALID,
    K.ACTIVE_CONTROLLER, K.CARTESIAN_CURRENT_POSITION, K.CARTESIAN_CURRENT_ORIENTATION, K.BASE_HEARTBEAT,
    K.GRIPPER_MODE, K.GRIPPER_DESIRED_WIDTH, K.GRIPPER_DESIRED_SPEED, K.GRIPPER_DESIRED_FORCE,
    K.EXT_WRENCH_BASE, K.EXT_JOINT_TORQUES,
)  # fmt: skip


class NotLocalized(RuntimeError):
    """A base target without a live base driver to take it."""


def _text(raw) -> str | None:
    if raw is None:
        return None
    return raw.decode() if isinstance(raw, bytes) else str(raw)


def _array(raw) -> np.ndarray | None:
    text = _text(raw)
    if not text:
        return None
    try:
        return np.asarray(json.loads(text), dtype=float)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _number(raw) -> float | None:
    try:
        return float(_text(raw))
    except (TypeError, ValueError):
        return None


def _flag(raw) -> bool:
    return (_text(raw) or "").strip().lower() in ("1", "true", "yes", "on")


def _list(values) -> str:
    return json.dumps([float(v) for v in values])


def gripper_status(busy, result, error, homed=None) -> dict | None:
    """{busy, result, error} from ChefBot's gripper driver's keys (franka_hand_behavior.yaml), None when it doesn't say."""
    b, r = _text(busy), _text(result)
    if b is None and r is None:
        return None
    calibration = {} if homed is None else {"homed": _flag(homed)}
    return {**calibration, "busy": b == "1", "result": (r or None), "error": _text(error) if r == "refused" else None}


def gripper_command(mode, width, speed, force) -> dict | None:
    """The gripper driver's last command as its keys hold it (they persist in Redis, whoever wrote them: a run, an
    earlier server, launch.sh's keys), as chefbot-v1's proprio says one: a grasp {kind, speed_mps, force_n} or a move
    {kind, width_m, speed_mps}; None if the keys don't say."""
    mode = (_text(mode) or "").strip()
    speed = _number(speed)
    if mode == K.GRIPPER_GRASP:
        return {"kind": "grasp", "speed_mps": speed if speed is not None else 0.05, "force_n": _number(force) or 20.0}
    if mode in (K.GRIPPER_MOVE, "o") and _number(width) is not None:
        return {"kind": "move", "width_m": _number(width), "speed_mps": speed if speed is not None else 0.05}
    return None


def base_scale(max_vel, base_max_vel) -> float:
    """hb1::max_vel_scale for a base target's speed limit `max_vel` (x, y, yaw) on a driver run at `base_max_vel`
    (xy, yaw): one scale for both, the tighter of the two (so a profile slower in yaw than the cap slows the base's
    planar speed too), within the driver's 0.1 .. 1."""
    scale = min(float(max_vel[0]) / base_max_vel[0], float(max_vel[2]) / base_max_vel[1], 1.0)
    return max(scale, 0.1)


class RedisRobot:
    """`redis` is a client with get / set / mget (redis.Redis, or a fake in tests)."""

    def __init__(self, redis, frames: BaseFrames, gripper: dict, base_max_vel: tuple[float, float],
                 mocap: MocapFreshness | None = None):  # fmt: skip
        self.r = redis
        self.frames = frames
        self.mocap = mocap or MocapFreshness()
        self.driver = Freshness(stale_after_s=0.25)  # the base driver's heartbeat (100 Hz when it runs)
        self.arm = Freshness(stale_after_s=0.25)  # the arm driver's joint readings (1 kHz, sensor noise, when it runs)
        self.driver_live = False  # at the last state read: the base driver's heartbeat changing
        self.gripper_speed = float(gripper["speed"])
        self.gripper_force = float(gripper["force"])
        self.base_max_vel = base_max_vel  # the base driver's --max-vel-xy, --max-vel-yaw
        # The arm driver's joints change every sample (sensor noise alone): frozen, the driver is gone (its last
        # values stay in Redis). When they last changed:
        self._arm_raw, self._arm_changed = None, time.monotonic()
        self._written: dict[str, str] = {}  # last value of each write-on-change key
        self.gripper_closed: bool | None = None  # this server's last gripper command (the driver's keys say it too)
        # The last arm and base commands passed on (the evidence recorder's arm_q_cmd and base_cmd)
        self.arm_q_cmd: list[float] | None = None
        self.base_cmd: dict | None = None

    # -- state ------------------------------------------------------------------

    def read_state(self) -> dict:
        v = dict(zip(_STATE_KEYS, self.r.mget(_STATE_KEYS)))
        if v[K.JOINT_POSITIONS] != self._arm_raw:
            self._arm_raw, self._arm_changed = v[K.JOINT_POSITIONS], time.monotonic()
        driver_live = self.driver.is_fresh(self.driver.update(v[K.BASE_HEARTBEAT], None))
        arm_live = self.arm.is_fresh(self.arm.update(v[K.JOINT_POSITIONS], None))
        # Odometry only from a running driver: Redis keeps hb1::current_pose after it stops.
        odom = _array(v[K.BASE_POSE]) if driver_live else None
        mocap_valid = _flag(v[K.MOCAP_VALID])
        mocap_age = self.mocap.update(v[K.MOCAP_POSITION], v[K.MOCAP_ORIENTATION])
        mocap_fresh = self.mocap.is_fresh(mocap_age)
        position, quat = _array(v[K.MOCAP_POSITION]), _array(v[K.MOCAP_ORIENTATION])
        # The base pose from mocap alone (no odometry needed), only when the publisher is live and tracking.
        mocap_pose = None
        if mocap_valid and mocap_fresh and position is not None and quat is not None:
            mocap_pose = self.frames.base_from_mocap(position, quat)
        self.driver_live = bool(driver_live)
        base_velocity = _array(v[K.BASE_VELOCITY]) if driver_live else None
        cart_position, cart_orientation = _array(v[K.CARTESIAN_CURRENT_POSITION]), _array(v[K.CARTESIAN_CURRENT_ORIENTATION])
        return {
            # The driver's own odometry and its velocity, as it reports them (no mocap in them), and mocap's base pose
            # on its own: the client ties the two (robot/localization.py, its one tie) and sends base_target_odom.
            "odom_pose": None if odom is None else [float(v) for v in odom[:3]],
            "odom_velocity": None if base_velocity is None else [float(v) for v in base_velocity[:3]],
            "mocap_valid": mocap_valid,  # the publisher's tracking flag, as stored (may be stale)
            "mocap_fresh": mocap_fresh,  # the pose changed within mocap.stale_after_s
            "mocap_age_s": mocap_age,  # seconds since the pose last changed; None: not since the server started
            "mocap_pose": mocap_pose,  # (x, y, yaw) world, from mocap alone; None unless valid and fresh
            "base_driver_live": driver_live,  # ChefBot's base driver is running (its heartbeat changes)
            "arm_live": arm_live,  # the arm driver is running: arm_q is current (else what Redis last held, or none)
            "arm_q": _array(v[K.JOINT_POSITIONS]),
            "arm_qd": _array(v[K.JOINT_VELOCITIES]),
            # Franka's external wrench estimate on the end effector, arm base frame (fx fy fz mx my mz; N, Nm), and the
            # joints' external torques: from ChefBot's arm driver, only while the arm driver runs (else None)
            "ee_wrench_root": _array(v[K.EXT_WRENCH_BASE]) if arm_live else None,
            "arm_tau_ext": _array(v[K.EXT_JOINT_TORQUES]) if arm_live else None,
            "arm_frozen_s": round(time.monotonic() - self._arm_changed, 3),  # > ~0.2 s: the arm driver isn't publishing
            "gripper_width": _number(v[K.GRIPPER_CURRENT_WIDTH]),
            "gripper_max_width": _number(v[K.GRIPPER_MAX_WIDTH]),
            "gripper_ready": _text(v[K.GRIPPER_READY]),
            # The gripper's last command as the driver's keys hold it (a new run starts from it: chefbot/host/guard.py)
            "gripper_command": (cmd := gripper_command(v[K.GRIPPER_MODE], v[K.GRIPPER_DESIRED_WIDTH], v[K.GRIPPER_DESIRED_SPEED],
                                                       v[K.GRIPPER_DESIRED_FORCE])),  # fmt: skip
            "gripper_closed_cmd": bool(self.gripper_closed) if cmd is None else cmd["kind"] == "grasp",
            "grasp_success": _text(v[K.GRIPPER_GRASP_SUCCESS]),
            "gripper_error": _text(v[K.GRIPPER_ERROR]),  # the hand's last refused command (ChefBot's driver), or None
            # The command's state and result (embodiments/grippers/franka_hand_behavior.yaml; the sims' hands give the
            # same): None from a driver that doesn't say (OpenSai's).
            "gripper_status": gripper_status(v[K.GRIPPER_BUSY], v[K.GRIPPER_RESULT], v[K.GRIPPER_ERROR], v[K.GRIPPER_HOMED]),
            "controller": _text(v[K.ACTIVE_CONTROLLER]),
            # The arm controller's own pose of the point it moves (arm base frame), for checking frames.
            "driver_position": cart_position,
            "driver_orientation": None if cart_orientation is None else cart_orientation.reshape(3, 3),
        }

    # -- commands ---------------------------------------------------------------

    def arm_joints(self, q) -> None:
        """Joint targets to the joint controller (goal first, then the switch, as ZitiBot does)."""
        q = np.asarray(q, dtype=float).reshape(-1)
        self.r.set(K.JOINT_GOAL_POSITION, _list(q))
        self.arm_q_cmd = [float(v) for v in q]
        if self._written.get(K.ACTIVE_CONTROLLER) != K.JOINT_CONTROLLER:
            zeros = _list(np.zeros_like(q))
            self.r.set(K.JOINT_GOAL_VELOCITY, zeros)
            self.r.set(K.JOINT_GOAL_ACCELERATION, zeros)
        self._set_on_change(K.ACTIVE_CONTROLLER, K.JOINT_CONTROLLER)

    def arm_pose(self, position, orientation) -> None:
        """A pose of the Cartesian controller's point (arm base frame) to the Cartesian controller."""
        self.r.set(K.CARTESIAN_GOAL_POSITION, _list(np.asarray(position, dtype=float).reshape(3)))
        self.r.set(K.CARTESIAN_GOAL_ORIENTATION, json.dumps(np.asarray(orientation, dtype=float).reshape(3, 3).tolist()))
        self._set_on_change(K.ACTIVE_CONTROLLER, K.CARTESIAN_CONTROLLER)

    def gripper(self, closed: bool) -> None:
        """Closed: a grasp; open: a move to full width; at the configured speed and force, when it changes from the
        driver's last command (its mode key: a grasp is closed, a move open), or this server's when the keys don't say."""
        mode = (_text(self.r.get(K.GRIPPER_MODE)) or "").strip()
        current = {K.GRIPPER_GRASP: True, K.GRIPPER_MOVE: False, "o": False, "idle": None}.get(mode, self.gripper_closed)
        if closed == current:
            self.gripper_closed = current
            return
        if closed:
            self.gripper_grasp(self.gripper_speed, self.gripper_force)
        else:
            self.gripper_move(_number(self.r.get(K.GRIPPER_MAX_WIDTH)) or 0.08, self.gripper_speed)

    def gripper_move(self, width: float, speed: float) -> None:
        """libfranka's move(width, speed) (the driver retries 1 cm wider when something stops the fingers)."""
        self.gripper_closed = False
        self._gripper_command(K.GRIPPER_MOVE, width, speed, self.gripper_force)

    def gripper_grasp(self, speed: float, force: float) -> None:
        """libfranka's grasp(0, speed, force, 1.0, 1.0): close until the fingers stop, then hold `force`; the driver
        reports grasp_success."""
        self.gripper_closed = True
        self.r.set(K.GRIPPER_GRASP_SUCCESS, K.GRIPPER_PENDING)
        self._gripper_command(K.GRIPPER_GRASP, 0.0, speed, force)

    def _gripper_command(self, mode: str, width: float, speed: float, force: float) -> None:
        new = {K.GRIPPER_DESIRED_WIDTH: str(min(max(float(width), 0.0), 0.08)), K.GRIPPER_DESIRED_SPEED: str(min(max(float(speed), 0.01), 0.1)),
               K.GRIPPER_DESIRED_FORCE: str(min(max(float(force), 0.1), 70.0)), K.GRIPPER_MODE: mode}  # fmt: skip
        old = dict(zip(new, self.r.mget(list(new))))
        changed = any(_number(old[k]) != _number(v) for k, v in new.items() if k != K.GRIPPER_MODE) or _text(old[K.GRIPPER_MODE]) != mode
        if changed:  # the driver runs a command when a key changes: busy until it reports the result (an unchanged one
            # is no command to it, so nothing would clear busy)
            self.r.set(K.GRIPPER_RESULT, "")
            self.r.set(K.GRIPPER_BUSY, "1")
        for k in (K.GRIPPER_DESIRED_WIDTH, K.GRIPPER_DESIRED_SPEED, K.GRIPPER_DESIRED_FORCE, K.GRIPPER_MODE):
            self.r.set(k, new[k])

    def base_target_odom(self, pose_odom, max_vel) -> None:
        """Drive to a pose in the driver's own odometry within `max_vel` (never faster than the driver's own limits).
        Needs only a live base driver: the client that sends it localizes (and refuses without mocap) itself. Each
        target bumps hb1::cmd_seq; ChefBot's driver brakes once it stops changing."""
        if not self.driver_live:
            raise NotLocalized("the base driver is not running: base target refused")
        self._set_on_change(K.BASE_MAX_VEL_SCALE, f"{base_scale(max_vel, self.base_max_vel):.3f}")
        x, y, yaw = (float(v) for v in pose_odom)
        self.r.set(K.BASE_DESIRED_POSE, f"[{x}, {y}, {yaw}]")
        self.base_cmd = {"pose": [x, y, yaw], "max_vel": [float(v) for v in max_vel], "t": time.monotonic()}
        self.r.incr(K.BASE_CMD_SEQ)
        self._written.pop(K.BASE_STOP, None)

    def base_hold(self) -> None:
        """Decelerate and hold where it is (the driver resets the flag once it has)."""
        self._set_on_change(K.BASE_STOP, "stop")
        self.base_cmd = {"hold": True, "t": time.monotonic()}

    def halt(self) -> None:
        """Hold the arm where it is and stop the base; the gripper stays as it is."""
        q = _array(self.r.get(K.JOINT_POSITIONS))
        if q is not None and q.size:
            self._written.pop(K.ACTIVE_CONTROLLER, None)
            self.arm_joints(q)
        self._written.pop(K.BASE_STOP, None)
        self.base_hold()

    def wait_gripper_ready(self, timeout_s: float = 30.0) -> bool:
        """True once the gripper driver has homed (or does not report it)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ready = _text(self.r.get(K.GRIPPER_READY))
            if ready is None or ready.strip() == "1":
                return True
            time.sleep(0.1)
        return False

    def _set_on_change(self, key: str, value: str) -> None:
        if self._written.get(key) != value:
            self.r.set(key, value)
            self._written[key] = value
