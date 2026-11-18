"""RealEnv: the real robot as an Env, through the onboard server (chefbot/onboard) on the robot.

The robot's own drivers do the control: the base drives to pose targets (set_base_target), the
arm's controller moves to poses (set_arm_pose_target) or joint targets. State arrives at a fixed
rate and get_state returns the latest; commands go out without waiting. While nothing else is
sent, a heartbeat keeps the server's watchdog from holding the robot.

Frames: arm targets go out in the frame the arm's controller uses (its point, in the arm base
frame: `flange_to_control`), so the server passes them through. get_state's base pose is the base
driver's odometry, and mocap is its own reading (EnvState.localization): the robot layer ties the
two (robot/localization.py), sends base targets in odometry, and refuses to drive without mocap.
Camera poses come from their mounts here (`cameras`), in odometry like the base, as the server
sends images only: each frame comes with the robot's state at its capture (the wrist camera posed through the arm's
joints then, the base's cameras by the odometry then), as a simulator poses a frame on the physics state it rendered;
a frame from an older server, without it, is posed by the latest state. Frames come on their own connection (the
server's frames channel), so one never delays the state stream. localization() is the scripts' read-only view of
mocap's status.

A motion command the server refuses (an error naming the command: the base driver not running, a bad target) is a
fault: the next wait_for_next_tick raises CommandRefused with the server's message (the robot layer then holds, and
the run sees it), as a refused command stops a simulated run.

gripper_last_command() is the gripper's last command as the driver's keys hold it (a run starts from it: the robot
layer's CommandGuard.reset_gripper). episode_begin / episode_end / episode_status: evidence episodes recorded on the
robot computer (docs/evidence.md; environments/real/evidence.py has the same over the server's side channel).
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from chefbot.interface.env import Env
from chefbot.interface.transport import onboard as P
from chefbot.interface.transport.protocol import pack, unpack
from chefbot.interface.types import RGBD, EnvState, LocalizationReading, Pose2D

log = logging.getLogger(__name__)
CONFIG = Path(__file__).resolve().parent / "config.yaml"


def load_config(path: str | Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def planar(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


class RobotHalted(RuntimeError):
    """The onboard server held the robot (watchdog, or a halt)."""


from chefbot.host.hardware import CommandRefused  # noqa: E402  (one class for the robot and the sims: hardware.py)


def _refused_op(message: dict) -> str | None:
    """The command an error reply refused, if it names one (`op`; an older server's message starts "op: ...")."""
    op = message.get("op")
    if op is None:
        head = str(message.get("message", "")).split(":", 1)[0].strip()
        op = head if ":" in str(message.get("message", "")) else None
    return op if op in P.COMMANDS else None


@dataclass(frozen=True)
class Localization:
    """Where the base is and how much to trust it, from the latest state (RealEnv.localization).

    `mocap_pose` is the base pose from mocap alone, None unless the publisher is live (`mocap_fresh`) and
    tracking (`mocap_valid`). `odom_pose` is the base driver's odometry as it reports it (None without the
    driver); the robot layer ties the two (robot/localization.py). `state_age_s`: how old this state message
    is; `state_current`: within RealEnv's max_state_age_s.
    """

    mocap_pose: Pose2D | None
    mocap_valid: bool
    mocap_fresh: bool
    mocap_age_s: float | None
    odom_pose: Pose2D | None
    state_age_s: float
    state_current: bool
    seq: int

    @property
    def live(self) -> bool:
        """A pose to act on: mocap tracking now, in a state that is itself current."""
        return self.mocap_pose is not None and self.state_current


class RealEnv(Env):
    def __init__(
        self,
        url: str,
        flange_to_control: np.ndarray,
        cameras: dict | None = None,
        flange_in_base=None,
        velocity_horizon_s: float = 0.5,
        heartbeat_s: float = 0.1,
        max_state_age_s: float = 0.5,
        open_timeout_s: float = 10.0,
        trackers: dict | None = None,
        require_arm: bool = True,
        require_base: bool = True,
    ):
        """`cameras`: name -> {parent: "base" | "flange", T: 4x4 camera (OpenCV axes) in the parent}.
        `require_arm`: get_state refuses without joint readings (False: base-only runs, arm_q then None).
        `require_base`: get_state refuses without base odometry (False: arm-only runs with the base held or its driver
        down; the base is then taken to stand still at the odometry origin).
        `flange_in_base(q) -> 4x4` places the flange for wrist cameras. `trackers`: name -> MountTracker (mount_track.py)
        for base cameras whose mount it keeps current from the hand's marker card in their frames."""
        self.flange_to_control = np.asarray(flange_to_control, dtype=float)
        self.camera_mounts = cameras or {}
        self.trackers = trackers or {}
        self._flange_in_base = flange_in_base
        self.velocity_horizon_s = velocity_horizon_s
        self.max_state_age_s = max_state_age_s
        # Entered here and closed in close(): the connection outlives this call.
        self._conn = connect(url, max_size=None, open_timeout=open_timeout_s).__enter__()
        hello = unpack(self._conn.recv(timeout=open_timeout_s))
        if hello.get("type") != P.HELLO:
            self._conn.close()
            raise RuntimeError(f"onboard server refused: {hello.get('message', hello)}")
        if hello.get("version") != P.VERSION:
            self._conn.close()
            raise RuntimeError(f"onboard server speaks protocol {hello.get('version')}, this client {P.VERSION}")
        self.server_cameras: list[str] = hello.get("cameras", [])
        self.server_limits: dict = hello.get("limits", {})
        self.server_evidence = int(hello.get("evidence") or 0)  # the server's EVIDENCE_VERSION (0: it doesn't record)
        self._frames = None  # the frames channel (None: an older server's, frames on this connection)
        self._frames_lock = threading.Lock()
        if hello.get("frames"):
            try:
                frames = connect(url.rstrip("/") + hello["frames"], max_size=None, open_timeout=open_timeout_s).__enter__()
                if unpack(frames.recv(timeout=open_timeout_s)).get("type") == P.HELLO:
                    self._frames = frames
                else:
                    frames.close()
            except Exception as exc:  # noqa: BLE001  (frames then come on the client's connection)
                log.warning("the onboard server's frames channel: %s: %s; frames on the state's connection", type(exc).__name__, exc)
        self._t0 = time.monotonic()
        self._send_lock = threading.Lock()
        self._last_send = time.monotonic()
        self._state: dict | None = None
        self._state_at = 0.0
        self._first_state = threading.Event()
        self._replies: dict[int, dict] = {}
        self._reply_ready = threading.Condition()
        self._ids = itertools.count()
        self._closed = threading.Event()
        self.halted: str | None = None  # why the server last held the robot
        self.refused: str | None = None  # the server's message for a motion command it refused (raised at the next tick)
        self.require_arm = bool(require_arm)
        self.require_base = bool(require_base)
        self.errors: list[str] = []
        self._gripper_closed: bool | None = None
        self._base_holding = False
        self._next_tick: float | None = None
        self._reader = threading.Thread(target=self._read, name="real-env-reader", daemon=True)
        self._reader.start()
        self._heartbeat = threading.Thread(target=self._beat, args=(heartbeat_s,), name="real-env-heartbeat", daemon=True)
        self._heartbeat.start()

    @classmethod
    def from_config(cls, flange_to_control: np.ndarray, path: str | Path = CONFIG, url: str | None = None, flange_in_base=None,
                    require_arm: bool = True, require_base: bool = True) -> "RealEnv":  # fmt: skip
        c = load_config(path)
        cameras = {name: {"parent": m["parent"], "T": np.asarray(m["T"], dtype=float)} for name, m in (c.get("cameras") or {}).items()}
        trackers = {}
        for name, m in (c.get("cameras") or {}).items():
            if m.get("track") and m["parent"] == "base" and flange_in_base is not None:
                from chefbot.interface.markers import hand_card_points
                from chefbot.interface.mount_track import MountTracker

                trackers[name] = MountTracker(m["track"]["T_flange_card"], hand_card_points(), pose=cameras[name]["T"])
        return cls(url or c["url"], flange_to_control, cameras, flange_in_base, c["velocity_horizon_s"], c["heartbeat_s"],
                   c["max_state_age_s"], trackers=trackers, require_arm=require_arm, require_base=require_base)  # fmt: skip

    # -- state ------------------------------------------------------------------

    def raw_state(self, timeout_s: float = 5.0) -> dict:
        """The latest state message as the server sent it."""
        if not self._first_state.wait(timeout_s):
            raise TimeoutError("no state from the onboard server")
        return self._state

    def gripper_last_command(self) -> dict | None:
        """The gripper's last command as the driver's keys hold it (whoever sent it), as chefbot-v1 says one; None from
        an older server or when the keys don't say."""
        cmd = self.raw_state().get("gripper_command")
        return dict(cmd) if isinstance(cmd, dict) else None

    def gripper_status(self) -> dict | None:
        """The gripper's command state and result as ChefBot's driver reports it ({busy, result, error}:
        embodiments/grippers/franka_hand_behavior.yaml); None from a driver or server that doesn't say."""
        st = self.raw_state().get("gripper_status")
        return dict(st) if isinstance(st, dict) else None

    def state_age(self) -> float:
        """Seconds since the last state message arrived (a camera frame on the link delays them)."""
        return time.monotonic() - self._state_at

    def localization(self) -> Localization:
        """The base's pose and the mocap's status. Needs no arm or base driver: mocap alone is enough."""
        s = self.raw_state()

        def pose(v) -> Pose2D | None:
            return None if v is None else Pose2D(*(float(x) for x in v))

        age = s.get("mocap_age_s")
        state_age = time.monotonic() - self._state_at
        return Localization(
            mocap_pose=pose(s.get("mocap_pose")),
            mocap_valid=bool(s.get("mocap_valid")),
            mocap_fresh=bool(s.get("mocap_fresh")),
            mocap_age_s=None if age is None else float(age),
            odom_pose=pose(s.get("odom_pose")),
            state_age_s=state_age,
            state_current=state_age <= self.max_state_age_s,
            seq=int(s.get("seq", -1)),
        )

    def get_state(self) -> EnvState:
        s = self.raw_state()
        age = time.monotonic() - self._state_at
        if age > self.max_state_age_s:
            raise RuntimeError(f"the robot's state is {age:.2f} s old: lost the onboard server?")
        odom = s.get("odom_pose")
        if odom is None:
            if self.require_base:
                raise RuntimeError("the robot reports no base odometry: is the base driver up?")
            odom = (0.0, 0.0, 0.0)  # arm only, the base held (or its driver down): it stands still at the odom origin
        if s["arm_q"] is None and self.require_arm:
            raise RuntimeError("the robot reports no joints: is the arm driver up?")
        n = 7 if s["arm_q"] is None else len(s["arm_q"])
        mocap = s.get("mocap_pose")
        mocap_age = s.get("mocap_age_s")
        return EnvState(
            base_pose=Pose2D(*(float(v) for v in odom)),
            base_velocity=np.zeros(3) if s.get("odom_velocity") is None else np.asarray(s["odom_velocity"], dtype=float),
            localization=LocalizationReading(None if mocap is None else Pose2D(*(float(v) for v in mocap)),
                                             float(mocap_age) if mocap_age is not None else math.inf),  # fmt: skip
            base_in_contact=False,  # not sensed
            time=time.monotonic() - self._t0,
            arm_q=None if s["arm_q"] is None else np.asarray(s["arm_q"], dtype=float),
            arm_qd=np.zeros(n) if s["arm_qd"] is None else np.asarray(s["arm_qd"], dtype=float),
            gripper_width=float(s["gripper_width"] or 0.0),
            gripper_closed_cmd=bool(self._gripper_closed),
            arm_in_contact=False,  # not sensed yet (the Franka's external torque estimate, later)
            # Franka's external wrench estimate on the end effector, in the arm base frame (ChefBot's arm driver)
            ee_wrench=None if s.get("ee_wrench_root") is None else np.asarray(s["ee_wrench_root"], dtype=float),
        )

    # -- commands ---------------------------------------------------------------

    def set_base_velocity(self, vx: float, vy: float, vyaw: float, frame: str = "world") -> None:
        """The base drives to poses; a velocity becomes a target `velocity_horizon_s` ahead, and zero a hold."""
        if abs(vx) < 1e-6 and abs(vy) < 1e-6 and abs(vyaw) < 1e-6:
            if not self._base_holding:
                self._send({"op": P.BASE_HOLD})
                self._base_holding = True
            return
        pose = self.get_state().base_pose
        if frame == "base":
            c, s = math.cos(pose.yaw), math.sin(pose.yaw)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        elif frame != "world":
            raise ValueError(f"unknown frame {frame!r}")
        h = self.velocity_horizon_s
        target = Pose2D(pose.x + vx * h, pose.y + vy * h, pose.yaw + vyaw * h)
        self.set_base_target(target, (math.hypot(vx, vy), math.hypot(vx, vy), abs(vyaw)))

    def set_base_target(self, pose: Pose2D, max_vel) -> bool:
        """A target in the base driver's odometry (get_state's frame)."""
        self._send({"op": P.BASE_TARGET_ODOM, "pose": [pose.x, pose.y, pose.yaw], "max_vel": [float(v) for v in max_vel]})
        self._base_holding = False
        return True

    def set_arm_joint_targets(self, q: np.ndarray) -> None:
        self._send({"op": P.ARM_JOINTS, "q": np.asarray(q, dtype=float)})

    def set_arm_pose_target(self, flange_pose: np.ndarray) -> bool:
        control = np.asarray(flange_pose, dtype=float) @ self.flange_to_control
        self._send({"op": P.ARM_POSE, "position": control[:3, 3].copy(), "orientation": control[:3, :3].copy()})
        return True

    def set_gripper(self, closed: float) -> None:
        closed = float(closed) >= 0.5
        if closed != self._gripper_closed:
            self._send({"op": P.GRIPPER, "closed": closed})
            self._gripper_closed = closed

    def gripper_move(self, width: float, speed: float) -> None:
        self._send({"op": P.GRIPPER_MOVE, "width": float(width), "speed": float(speed)})
        self._gripper_closed = False

    def gripper_grasp(self, speed: float, force: float) -> None:
        self._send({"op": P.GRIPPER_GRASP, "speed": float(speed), "force": float(force)})
        self._gripper_closed = True

    def halt(self, reason: str = "asked") -> None:
        self._send({"op": P.HALT, "reason": reason})

    # -- evidence episodes (recorded on the robot computer) -----------------------

    def episode_meta(self, note: str = "") -> dict:
        """The cameras' mounts and the arm's mount on the base: the robot side places its frames as camera_pose does."""
        arm_mount = None
        if self._flange_in_base is not None:
            from chefbot.interface import fr3

            q0 = np.zeros(7)
            arm_mount = (self._flange_in_base(q0) @ np.linalg.inv(fr3.flange(q0))).tolist()
        mounts = {n: {"parent": m["parent"], "T": np.asarray(m["T"], dtype=float).tolist()} for n, m in self.camera_mounts.items()}
        return {"note": note, "mounts": mounts, "arm_mount": arm_mount, "laptop_wall_t0": round(time.time(), 4)}

    def _episode(self, op: str, timeout_s: float, **fields) -> dict:
        if not self.server_evidence:
            raise RuntimeError("the onboard server doesn't record evidence (an older server: deploy the new one)")
        reply = self._request({"op": op, **fields}, timeout_s)
        if not reply.get("ok"):
            raise RuntimeError(f"{op}: {reply.get('error')}")
        return reply["episode"]

    def episode_begin(self, episode_id: str, note: str = "", meta: dict | None = None, timeout_s: float = 10.0) -> dict:
        """The robot computer starts recording episode `episode_id` (an open one is ended first)."""
        return self._episode(P.EPISODE_BEGIN, timeout_s, episode=episode_id, meta={**self.episode_meta(note), **(meta or {})})

    def episode_end(self, episode_id: str | None = None, reason: str = "ended", timeout_s: float = 10.0) -> dict:
        """The robot computer stops recording (it finishes the files in the background)."""
        return self._episode(P.EPISODE_END, timeout_s, episode=episode_id, reason=reason)

    def episode_status(self, timeout_s: float = 10.0) -> dict:
        return self._episode(P.EPISODE_STATUS, timeout_s)

    def _request(self, message: dict, timeout_s: float) -> dict:
        request_id = next(self._ids)
        self._send({**message, "id": request_id})
        with self._reply_ready:
            if not self._reply_ready.wait_for(lambda: request_id in self._replies, timeout_s):
                raise TimeoutError(f"no reply to {message.get('op')} in {timeout_s} s")
            return self._replies.pop(request_id)

    # -- cameras ----------------------------------------------------------------

    def get_camera_rgbd(self, cam: str, timeout_s: float = 10.0) -> RGBD:
        return self.camera_frame(cam, timeout_s)[0]

    def camera_frame(self, cam: str, timeout_s: float = 10.0) -> tuple[RGBD, Pose2D]:
        """A frame, posed by the robot's state at its capture, and the base pose (odometry) it was posed by."""
        if cam not in self.camera_mounts:
            raise KeyError(f"no mount for camera {cam!r} in envs/real config (have: {sorted(self.camera_mounts)})")
        reply = self._frame_request(cam, timeout_s)
        if not reply["ok"]:
            raise RuntimeError(f"camera {cam!r}: {reply['error']}")
        state = self.capture_state(reply)
        if cam in self.trackers:
            self._track(cam, reply, state)
        return RGBD(reply["rgb"], reply["depth"], reply["intrinsics"], self.camera_pose(cam, state)), state.base_pose

    def capture_state(self, reply: dict) -> EnvState:
        """The robot's state at a frame's capture, as get_state gives it (the latest state for an older server's
        frame, which doesn't carry one)."""
        s = reply.get("state")
        if not isinstance(s, dict):
            return self.get_state()
        odom = s.get("odom_pose")
        if odom is None:
            if self.require_base:
                raise RuntimeError("the robot reported no base odometry at the frame's capture: is the base driver up?")
            odom = (0.0, 0.0, 0.0)
        q = s.get("arm_q")
        if q is None and self.require_arm:
            raise RuntimeError("the robot reported no joints at the frame's capture: is the arm driver up?")
        n = 7 if q is None else len(q)
        mocap, mocap_age = s.get("mocap_pose"), s.get("mocap_age_s")
        return EnvState(
            base_pose=Pose2D(*(float(v) for v in odom)),
            base_velocity=np.zeros(3) if s.get("odom_velocity") is None else np.asarray(s["odom_velocity"], dtype=float),
            localization=LocalizationReading(None if mocap is None else Pose2D(*(float(v) for v in mocap)),
                                             float(mocap_age) if mocap_age is not None else math.inf),  # fmt: skip
            base_in_contact=False,
            time=time.monotonic() - self._t0,
            arm_q=None if q is None else np.asarray(q, dtype=float),
            arm_qd=np.zeros(n) if s.get("arm_qd") is None else np.asarray(s["arm_qd"], dtype=float),
            gripper_width=float(self.raw_state().get("gripper_width") or 0.0),
            gripper_closed_cmd=bool(self._gripper_closed),
            arm_in_contact=False,
        )

    def _frame_request(self, cam: str, timeout_s: float) -> dict:
        if self._frames is None:  # an older server: on the state's connection
            request_id = next(self._ids)
            self._send({"op": P.RGBD, "id": request_id, "camera": cam})
            with self._reply_ready:
                if not self._reply_ready.wait_for(lambda: request_id in self._replies, timeout_s):
                    raise TimeoutError(f"no frame from camera {cam!r} in {timeout_s} s")
                return self._replies.pop(request_id)
        with self._frames_lock:  # one request at a time on the frames channel; a late reply to an earlier one skipped
            request_id = next(self._ids)
            self._frames.send(pack({"op": P.RGBD, "id": request_id, "camera": cam}))
            deadline = time.monotonic() + timeout_s
            while True:
                left = deadline - time.monotonic()
                try:
                    if left <= 0:
                        raise TimeoutError
                    message = unpack(self._frames.recv(timeout=left))
                except TimeoutError:
                    raise TimeoutError(f"no frame from camera {cam!r} in {timeout_s} s") from None
                if message.get("id") != request_id:
                    continue
                if message.get("type") == P.ERROR:
                    raise RuntimeError(f"camera {cam!r}: {message.get('message')}")
                return message

    def _track(self, cam: str, reply: dict, state: EnvState) -> None:
        """The camera's mount from its tracker (the hand's card in this frame, the arm where it was then), when it has
        one; never fails the frame."""
        tracker = self.trackers[cam]
        try:
            tracker.update(reply["rgb"], reply["intrinsics"], state.arm_q, state.arm_qd, self._flange_in_base)
            if tracker.pose is not None:
                self.camera_mounts[cam]["T"] = tracker.pose
                if self.server_evidence:  # an open episode places this camera's frames by its tracked mount
                    self._send({"op": P.EPISODE_MOUNTS, "mounts": {cam: {"parent": "base", "T": np.asarray(tracker.pose, float).tolist()}}})
        except Exception as exc:  # the config's (or the last tracked) mount stands
            log.warning("tracking camera %r: %s: %s", cam, type(exc).__name__, exc)

    def keep_cameras_open(self, names) -> None:
        """The run starts holding the robot's cameras open (all of them, until this client goes; an older server: just
        `names`), so the first frame doesn't wait on a camera starting up."""
        self._send({"op": P.CAMERAS_KEEP, "cameras": list(names)})

    def camera_pose(self, cam: str, state: EnvState | None = None) -> np.ndarray:
        """Camera to world (OpenCV axes), from its mount and where the robot was in `state` (default: now)."""
        mount = self.camera_mounts[cam]
        state = self.get_state() if state is None else state
        world_base = planar(state.base_pose.x, state.base_pose.y, state.base_pose.yaw)
        if mount["parent"] == "base":
            return world_base @ mount["T"]
        if mount["parent"] == "flange":
            if self._flange_in_base is None:
                raise RuntimeError(f"camera {cam!r} is on the flange, but no flange_in_base was given")
            return world_base @ self._flange_in_base(state.arm_q) @ mount["T"]
        raise ValueError(f"camera {cam!r}: unknown parent {mount['parent']!r}")

    # -- time -------------------------------------------------------------------

    def wait_for_next_tick(self, dt: float) -> None:
        """Wall-clock ticks: sleep to the next one (or not at all, when running late)."""
        now = time.monotonic()
        self._next_tick = now + dt if self._next_tick is None or self._next_tick < now - dt else self._next_tick + dt
        time.sleep(max(0.0, self._next_tick - now))
        if self.halted:
            reason, self.halted = self.halted, None
            raise RobotHalted(f"the onboard server held the robot: {reason}")
        if self.refused:
            reason, self.refused = self.refused, None
            raise CommandRefused(f"the onboard server refused a command: {reason}")

    def close(self) -> None:
        self._closed.set()
        self._conn.close()
        if self._frames is not None:
            self._frames.close()

    # -- internals --------------------------------------------------------------

    def _send(self, message: dict) -> None:
        with self._send_lock:
            self._conn.send(pack(message))
            self._last_send = time.monotonic()

    def _beat(self, period_s: float) -> None:
        while not self._closed.wait(period_s / 2):
            if time.monotonic() - self._last_send >= period_s:
                try:
                    self._send({"op": P.HEARTBEAT})
                except ConnectionClosed:
                    return

    def _read(self) -> None:
        try:
            for raw in self._conn:
                message = unpack(raw)
                kind = message.get("type")
                if kind == P.STATE:
                    self._state, self._state_at = message, time.monotonic()
                    self._first_state.set()
                elif kind in (P.RGBD, P.EPISODE):
                    with self._reply_ready:
                        self._replies[message["id"]] = message
                        self._reply_ready.notify_all()
                elif kind == P.HALTED:
                    self.halted = message.get("reason", "")
                    print(f"[real] the robot was held: {self.halted}", flush=True)
                elif kind == P.ERROR:
                    self.errors.append(message.get("message", ""))
                    print(f"[real] onboard error: {message.get('message')}", flush=True)
                    if _refused_op(message) is not None:
                        self.refused = message.get("message", "")
        except ConnectionClosed:
            pass
        finally:
            self._closed.set()
