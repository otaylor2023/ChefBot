"""A stand-in robot for dry runs off the robot: a fake Redis, a simulated base and mocap, and the real onboard
server in front of them. The laptop tools (envs/real's RealEnv, scripts/real_nav, real_trials) cannot tell it
from the robot, so the same code paths run, without the hardware.

    with SimRobot(start=(0.285, 0.276, 3.134)) as sim:      # world pose (x, y, yaw) the base starts at
        env = RealEnv(sim.url, np.eye(4), require_arm=False)

    python -m chefbot.onboard.sim [--start X Y YAW_DEG]     # as a process: prints its url, Ctrl-C stops it

The drivers are the shared emulations every simulator runs (chefbot/host/hardware.py): the base is hb1's driver
(chefbot/host/hb1.py BaseDriver: ChefBot's DriverLoop itself, 0.3 s command timeout, hb1::stop's brake, the robot's
velocity and acceleration cap) driving an exact odometry, and mocap reports its pose in a world frame offset from
odometry, with optional noise; with `arm_q`, the arm is OpenSai's joint controller (chefbot/host/opensai.py) and the
Franka driver's limits (chefbot/host/franka.py) on a rough rigid arm. No wheel steering, slip or odometry drift, and
the arm's dynamics are not the FR3's: a check of the software, not of the robot's dynamics.

Its cameras (`cameras`, default the robot's two: wrist and pole) give synthetic 640x480 RGB-D frames at 15 fps (a
moving scene, not a rendering), so the server's frame requests and the evidence recorder (onboard/evidence.py) run as
on the robot; `evidence_dir` is where it records episodes (default a folder in the system's temp dir).
"""

from __future__ import annotations

import json
import math
import threading
import time

import numpy as np

from chefbot.onboard import keys as K
from chefbot.onboard.frames import compose


class FakeRedis:
    """get / set / mget / incr on a dict of strings, with every write recorded."""

    def __init__(self, values: dict | None = None):
        self.values = dict(values or {})
        self.writes: list[tuple[str, str]] = []

    def get(self, key):
        return self.values.get(key)

    def mget(self, keys):
        return [self.values.get(k) for k in keys]

    def set(self, key, value):
        self.values[key] = str(value)
        self.writes.append((key, str(value)))

    def incr(self, key):
        self.set(key, int(self.values.get(key, 0)) + 1)

    def written(self, key) -> list[str]:
        return [v for k, v in self.writes if k == key]


class _Unrecorded:
    """A FakeRedis as a driver writes it: its own keys set without filling the write record (the server's writes)."""

    def __init__(self, redis):
        self.r = redis

    def get(self, key):
        return self.r.values.get(key)

    def set(self, key, value):
        self.r.values[key] = str(value)

    def incr(self, key):
        self.set(key, int(self.r.values.get(key, 0)) + 1)


class SimBase:
    """The base driver and mocap together (see the module docstring): hb1's driver itself (chefbot/host/hb1.py
    BaseDriver: ChefBot's DriverLoop on a simulated Vehicle, at the robot's cap) on `redis`, in real time, its odometry
    exact (no drift, no slip), and mocap its pose in a world frame `world_from_odom` from it, with optional noise."""

    def __init__(self, redis, world_from_odom=(2.0, 1.0, 0.5), cap_vel=None, cap_accel=None, period_s=0.004, noise_m=0.0,
                 seed=0, embodiment: str = "tidybot_fr3"):  # fmt: skip
        from chefbot.host.hb1 import BaseDriver
        from chefbot.interface.limits import base_cap

        cap = base_cap(embodiment)  # the robot's hard base cap: launch.sh runs the driver at it
        self.redis, self.w, self.dt, self.noise = redis, world_from_odom, period_s, noise_m
        self.rng = np.random.default_rng(seed)
        self.driver = BaseDriver(cap_vel or cap["vel"], cap_accel or cap["accel"], store=_Unrecorded(redis), quiet=False)  # (its lines
        # print, as the robot's do: a quiet driver would swallow the server threads' prints while it steps)
        self.odom, self.dx = np.zeros(3), np.zeros(3)
        self._t0 = time.monotonic()
        self.driver.reset(self.odom, 0.0)  # the driver started: it publishes its pose and heartbeat from now
        self.stopped = threading.Event()
        self.mocap_lost = threading.Event()
        self.publish_mocap()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def world_pose(self) -> np.ndarray:
        return compose(self.w, self.odom)

    def publish_mocap(self):
        r = self.redis.values
        if not self.mocap_lost.is_set():
            x, y, yaw = self.world_pose
            n = self.rng.normal(0, self.noise, 2) if self.noise else (0.0, 0.0)
            r[K.MOCAP_POSITION] = json.dumps([x + n[0], y + n[1], 0.44 + 1e-9 * float(r.get(K.BASE_HEARTBEAT, 0))])  # a new frame
            r[K.MOCAP_ORIENTATION] = json.dumps([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
            r[K.MOCAP_VALID] = "1"

    def _run(self):
        t_prev = 0.0
        while not self.stopped.wait(self.dt):
            t = time.monotonic() - self._t0
            v = self.driver.tick(t, self.odom, self.dx)  # the driver's commanded velocity (odometry frame)
            self.odom = self.odom + v * (t - t_prev)
            self.dx, t_prev = v, t
            self.publish_mocap()

    def stop(self):
        """The driver stops: no more heartbeat (its last keys stay in Redis, as on the robot)."""
        self.stopped.set()
        self._thread.join()


class SimArm:
    """The arm's drivers: OpenSai's joint controller as ChefBot configures it (chefbot/host/opensai.py: its OTG and the
    joint task's torque, M qdd_d + the impedance) and the Franka driver's joint-limit safety and saturation
    (chefbot/host/franka.py) on a rough rigid arm (each joint its own inertia `inertia`, gravity compensated, no
    coupling), in real time at OpenSai's 1 kHz. It publishes the joints (with sensor noise: the real ones change every
    sample) while the controller takes joint goals from Redis as on the robot (robot_io.arm_joints: the goal, then
    active_controller_name; a switch restarts the trajectory where the arm is). A joint past its position limit is
    Franka's reflex: the arm stops and the driver publishes nothing more (`reflex` says why)."""

    INERTIA = (0.8, 0.8, 0.5, 0.4, 0.1, 0.1, 0.08)  # kg m2, about the FR3's at its ready pose: not a model of it

    def __init__(self, redis, q0, dt: float = 0.001, noise_rad: float = 1e-5, inertia=INERTIA, seed: int = 0):
        from chefbot.host.franka import DriverSafety
        from chefbot.host.opensai import JointController

        self.redis, self.dt, self.noise = redis, float(dt), float(noise_rad)
        self.I = np.asarray(inertia, float)
        self.q, self.qd = np.asarray(q0, float).copy(), np.zeros(7)
        self.jc = JointController(self.dt)
        self.jc.reset(self.q)
        self.safety = DriverSafety()
        self.rng = np.random.default_rng(seed)
        self.reflex: str | None = None
        self._controller = None
        self._goal_raw = None
        self.stopped = threading.Event()
        self._publish()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _publish(self):
        r = self.redis.values
        r[K.JOINT_POSITIONS] = json.dumps((self.q + self.rng.normal(0, self.noise, 7)).tolist())
        r[K.JOINT_VELOCITIES] = json.dumps(self.qd.tolist())

    def _commands(self):
        r = self.redis.values
        ctl = r.get(K.ACTIVE_CONTROLLER)
        if ctl != self._controller:
            self._controller = ctl
            self.jc.reset(self.q)  # OpenSai re-initializes a controller's tasks to the arm's state on a switch
            self._goal_raw = None
        if ctl == K.JOINT_CONTROLLER and r.get(K.JOINT_GOAL_POSITION) != self._goal_raw:
            self._goal_raw = r.get(K.JOINT_GOAL_POSITION)
            try:
                self.jc.set_goal(np.asarray(json.loads(self._goal_raw), float))
            except (TypeError, ValueError):
                pass

    def step(self):
        """One 1 kHz cycle."""
        from chefbot.host.franka import reflex

        if self.reflex is not None:
            return
        self._commands()
        self.jc.update()
        M = np.diag(self.I)
        tau = self.safety.limit(self.jc.torque(self.q, self.qd, M), self.q, self.qd, M)
        self.qd = self.qd + tau / self.I * self.dt
        self.q = self.q + self.qd * self.dt
        self.reflex = reflex(self.q)
        if self.reflex is not None:  # the brakes: it stops where it is, and the driver exits (its last keys stay)
            self.qd[:] = 0.0
            return
        self._publish()

    def _run(self):
        t_next = time.monotonic()
        while not self.stopped.wait(0.002):
            n = 0
            while t_next <= time.monotonic() and n < 50:
                self.step()
                t_next += self.dt
                n += 1
            t_next = max(t_next, time.monotonic() - self.dt)

    def stop(self):
        self.stopped.set()
        self._thread.join()


class FakeCamera:
    """A RealSense stand-in: synthetic aligned RGB-D frames at `fps` (each grab waits for the next frame, as
    wait_for_frames does): a textured gradient with a block sliding across it, and depth a tilted plane with the block
    nearer, both with a little noise."""

    def __init__(self, name: str, width: int = 640, height: int = 480, fps: float = 15.0, seed: int = 0):
        self.name, self.width, self.height, self.fps = name, width, height, fps
        self.open, self.last_used, self.grabs = False, 0.0, 0
        self.rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:height, 0:width]
        tex = (16 * np.sin(xx / 7.0) * np.cos(yy / 11.0)).astype(np.int16)
        self.bg = np.stack([(xx * 200 // width + tex), (yy * 200 // height + tex), np.full_like(xx, 90) + tex], -1).clip(0, 255).astype(np.uint8)
        self.plane = (0.8 + 0.6 * yy / height).astype(np.float32)
        self.K = np.array([[600.0, 0.0, width / 2], [0.0, 600.0, height / 2], [0.0, 0.0, 1.0]])
        self._next = 0.0

    def grab(self) -> dict:
        now = time.monotonic()
        if not self.open:
            self.open, self._next = True, now
        self._next = max(self._next + 1.0 / self.fps, now)
        time.sleep(max(0.0, self._next - now))
        self.grabs += 1
        x = int((self.grabs * 7) % (self.width - 80))
        rgb = self.bg.copy()
        rgb[200:280, x : x + 80] = (220, 40, 40)
        rgb = np.clip(rgb.astype(np.int16) + self.rng.integers(-3, 4, rgb.shape, dtype=np.int16), 0, 255).astype(np.uint8)
        depth = self.plane.copy()
        depth[200:280, x : x + 80] = 0.5
        depth += self.rng.normal(0.0, 0.002, depth.shape).astype(np.float32)
        depth[:8, :8] = 0.0  # no data
        self.last_used = time.monotonic()
        return {"rgb": rgb, "depth": depth, "intrinsics": self.K.copy()}

    def close(self):
        self.open = False


def fake_cameras(names=("wrist", "pole"), idle_s: float = 10.0):
    from chefbot.onboard.cameras import Cameras

    return Cameras([], idle_s=idle_s, cameras={n: FakeCamera(n, seed=i) for i, n in enumerate(names)})


class SimRobot:
    """FakeRedis + SimBase + the real onboard server on a free local port. `start`: the base's world pose."""

    def __init__(self, start=(0.0, 0.0, 0.0), noise_m=0.0, seed=0, cameras=("wrist", "pole"), evidence_dir=None,
                 evidence: dict | None = None, arm_q=None):  # fmt: skip
        """arm_q: the arm's drivers too (SimArm), the arm starting there; None: no arm driver."""
        import tempfile
        from pathlib import Path

        import yaml

        from chefbot.onboard.server import build

        real = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text())
        config = {
            "server": {"host": "127.0.0.1", "port": 0, "state_hz": 50, "watchdog_s": 0.3, "camera_idle_s": 10},
            "base": {"marker_yaw_offset_deg": 0.0, "marker_xy": [0.0, 0.0], "mocap_stale_s": 0.25},
            "gripper": {"speed": 0.05, "force": 20.0},
            "cameras": [],
            "evidence": {"dir": str(evidence_dir or Path(tempfile.gettempdir()) / "chefbot_evidence_sim"), **(evidence or {})},
        }  # fmt: skip
        self.redis = FakeRedis({K.MOCAP_VALID: "1"})
        self.base = SimBase(self.redis, world_from_odom=tuple(start), noise_m=noise_m, seed=seed,
                            embodiment=real.get("embodiment", "tidybot_fr3"))  # fmt: skip
        self.arm = None if arm_q is None else SimArm(self.redis, arm_q, seed=seed)
        self.server = build(config, self.redis)
        self.server.cameras = fake_cameras(cameras or ())
        self.server.start()
        self.url = self.server.url

    def close(self):
        self.base.stop()
        if self.arm is not None:
            self.arm.stop()
        self.server.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main() -> None:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="A simulated robot behind the real onboard server (see the module docstring).")
    ap.add_argument("--start", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sim = SimRobot(start=(args.start[0], args.start[1], math.radians(args.start[2])), seed=args.seed)
    print(sim.url, flush=True)
    try:
        sys.stdin.read()  # until the parent closes stdin, or Ctrl-C
    except KeyboardInterrupt:
        pass
    finally:
        sim.close()


if __name__ == "__main__":
    main()
