"""A stand-in robot for dry runs off the robot: a fake Redis, a simulated base and mocap, and the real onboard
server in front of them. The laptop tools (envs/real's RealEnv, scripts/real_nav, real_trials) cannot tell it
from the robot, so the same code paths run, without the hardware.

    with SimRobot(start=(0.285, 0.276, 3.134)) as sim:      # world pose (x, y, yaw) the base starts at
        env = RealEnv(sim.url, np.eye(4), require_arm=False)

    python -m chefbot.onboard.sim [--start X Y YAW_DEG]     # as a process: prints its url, Ctrl-C stops it

The simulated base does what driver.py does with commands: it moves toward hb1::desired_pose while hb1::cmd_seq
keeps changing (0.5 s timeout), brakes on hb1::stop, and publishes odometry and a heartbeat; mocap reports its
pose in a world frame offset from odometry, with optional noise. It moves at a constant speed with no
acceleration limits, wheel steering or slip: a check of the software, not of the robot's dynamics.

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


class SimBase:
    """The base driver and mocap together (see the module docstring)."""

    def __init__(self, redis, world_from_odom=(2.0, 1.0, 0.5), speed=0.5, yaw_rate=1.0, period_s=0.005,
                 timeout_s=0.5, noise_m=0.0, seed=0):  # fmt: skip
        self.redis, self.w = redis, world_from_odom
        self.speed, self.yaw_rate, self.dt, self.timeout, self.noise = speed, yaw_rate, period_s, timeout_s, noise_m
        self.rng = np.random.default_rng(seed)
        self.odom = np.zeros(3)
        self.stopped = threading.Event()
        self.mocap_lost = threading.Event()
        self.publish()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def world_pose(self) -> np.ndarray:
        return compose(self.w, self.odom)

    def publish(self):
        r = self.redis.values
        r[K.BASE_POSE] = json.dumps(self.odom.tolist())
        r[K.BASE_VELOCITY] = "[0.0, 0.0, 0.0]"
        r[K.BASE_HEARTBEAT] = str(int(r.get(K.BASE_HEARTBEAT, "0")) + 1)
        if not self.mocap_lost.is_set():
            x, y, yaw = self.world_pose
            n = self.rng.normal(0, self.noise, 2) if self.noise else (0.0, 0.0)
            r[K.MOCAP_POSITION] = json.dumps([x + n[0], y + n[1], 0.44 + 1e-9 * float(r[K.BASE_HEARTBEAT])])  # a new frame
            r[K.MOCAP_ORIENTATION] = json.dumps([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
            r[K.MOCAP_VALID] = "1"

    def _run(self):
        seq, seq_at = self.redis.values.get(K.BASE_CMD_SEQ), None
        while not self.stopped.wait(self.dt):
            now = time.monotonic()
            if self.redis.values.get(K.BASE_CMD_SEQ) != seq:
                seq, seq_at = self.redis.values.get(K.BASE_CMD_SEQ), now
            fresh = seq_at is not None and now - seq_at <= self.timeout and self.redis.values.get(K.BASE_STOP) != "stop"
            if self.redis.values.get(K.BASE_STOP) == "stop":
                self.redis.values[K.BASE_STOP] = "ok"
                seq_at = None
            if fresh:
                goal = np.array(json.loads(self.redis.values[K.BASE_DESIRED_POSE]))
                step = goal - self.odom
                step[2] = math.atan2(math.sin(step[2]), math.cos(step[2]))
                n = np.linalg.norm(step[:2])
                try:
                    scale = min(max(float(self.redis.values.get(K.BASE_MAX_VEL_SCALE, "1.0")), 0.1), 1.0)
                except ValueError:
                    scale = 1.0
                if n > scale * self.speed * self.dt:  # as the driver: never faster than scale x its ceiling
                    step[:2] *= scale * self.speed * self.dt / n
                step[2] = np.clip(step[2], -self.yaw_rate * self.dt, self.yaw_rate * self.dt)
                self.odom = self.odom + step
            self.publish()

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

    def __init__(self, start=(0.0, 0.0, 0.0), speed=None, yaw_rate=None, noise_m=0.0, seed=0, cameras=("wrist", "pole"),
                 evidence_dir=None, evidence: dict | None = None):  # fmt: skip
        import tempfile
        from pathlib import Path

        import yaml

        from chefbot.interface.limits import base_cap
        from chefbot.onboard.server import build

        real = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text())
        cap = base_cap(real.get("embodiment", "tidybot_fr3"))["vel"]  # the robot's hard base cap: the driver runs at it
        config = {
            "server": {"host": "127.0.0.1", "port": 0, "state_hz": 50, "watchdog_s": 0.3, "camera_idle_s": 10},
            "base": {"marker_yaw_offset_deg": 0.0, "marker_xy": [0.0, 0.0], "mocap_stale_s": 0.25},
            "gripper": {"speed": 0.05, "force": 20.0},
            "cameras": [],
            "evidence": {"dir": str(evidence_dir or Path(tempfile.gettempdir()) / "chefbot_evidence_sim"), **(evidence or {})},
        }  # fmt: skip
        speed = float(cap[0]) if speed is None else speed
        yaw_rate = float(cap[2]) if yaw_rate is None else yaw_rate
        self.redis = FakeRedis({K.MOCAP_VALID: "1"})
        self.base = SimBase(self.redis, world_from_odom=tuple(start), speed=speed, yaw_rate=yaw_rate, noise_m=noise_m, seed=seed)
        self.server = build(config, self.redis)
        self.server.cameras = fake_cameras(cameras or ())
        self.server.start()
        self.url = self.server.url

    def close(self):
        self.base.stop()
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
