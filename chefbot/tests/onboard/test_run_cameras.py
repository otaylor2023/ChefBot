"""The real robot as the sims are, for cameras and refused commands: a run holds every camera open until it goes, each
frame comes with the robot's state at its capture (and is posed by it), frames come on their own channel, and a motion
command the server refuses faults the run."""

import json
import threading
import time

import numpy as np
import pytest
from websockets.sync.client import connect

from chefbot import embodiments
from chefbot.environments.real.env import CommandRefused, RealEnv, planar
from chefbot.interface import fr3
from chefbot.interface.transport import onboard as P
from chefbot.interface.transport.protocol import pack, unpack
from chefbot.onboard import keys as K
from chefbot.onboard.cameras import Cameras
from chefbot.onboard.server import build
from chefbot.onboard.sim import FakeRedis
from chefbot.tests.onboard.test_onboard import CONFIG, Q, FakePublisher, driver_values, wait_until

ARM_MOUNT = np.eye(4)
ARM_MOUNT[2, 3] = 0.335
POLE = planar(0.1, -0.2, 0.3, z=1.0)
MOUNTS = {"wrist": {"parent": "flange", "T": np.eye(4)}, "pole": {"parent": "base", "T": POLE}}


class Cam:
    """A camera stand-in: counts its openings and closings; frames ~2 MB like the RealSense's (640x480 RGB + depth)."""

    def __init__(self, small=True, on_grab=None):
        self.open, self.opened, self.closed, self.grabs = False, 0, 0, 0
        self.small, self.on_grab = small, on_grab

    def grab(self):
        if not self.open:
            self.open, self.opened = True, self.opened + 1
        self.grabs += 1
        if self.on_grab is not None:
            self.on_grab()
        h, w = (4, 6) if self.small else (480, 640)
        return {"rgb": np.zeros((h, w, 3), np.uint8), "depth": np.ones((h, w), np.float32), "intrinsics": np.eye(3)}

    def close(self):
        if self.open:
            self.open, self.closed = False, self.closed + 1


class Arm:
    """The arm driver publishing (joints with sensor noise): the layer's liveness check passes."""

    def __init__(self, redis, q=Q):
        self.q, self.stopped = np.array(q, dtype=float), threading.Event()
        rng = np.random.default_rng(0)

        def run():
            while not self.stopped.wait(0.002):
                redis.values[K.JOINT_POSITIONS] = json.dumps((self.q + rng.normal(0, 1e-6, 7)).tolist())

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stopped.set()
        self.thread.join()


@pytest.fixture
def served():
    redis = FakeRedis(driver_values())
    publisher = FakePublisher(redis)
    server = build(CONFIG, redis)
    server.cameras = Cameras([], cameras={"wrist": Cam(), "pole": Cam()})
    server.start()
    yield server, redis
    publisher.stop()
    server.shutdown()


def client(server, **kw):
    return RealEnv(server.url, np.eye(4), cameras={k: dict(v) for k, v in MOUNTS.items()},
                   flange_in_base=lambda q: ARM_MOUNT @ fr3.flange(q), **kw)  # fmt: skip


# -- cameras open for the whole run --------------------------------------------------------------------------------------


def test_a_runs_cameras_stay_open_across_idle_gaps_and_close_when_it_goes(served):
    server, _ = served
    cams = server.cameras.cameras
    env = client(server)
    try:
        env.raw_state()
        time.sleep(0.2)
        assert not any(c.open for c in cams.values())  # a client that only watches opens none
        env.set_arm_joint_targets(Q)  # the run's first command: every camera opens
        wait_until(lambda: all(c.open for c in cams.values()))
        env.get_camera_rgbd("pole")
        time.sleep(1.5)  # an idle gap (the old server closed an unkept camera after camera_idle_s)
        env.get_camera_rgbd("wrist")
        env.get_camera_rgbd("pole")
        assert all(c.open and c.opened == 1 and c.closed == 0 for c in cams.values())
    finally:
        env.close()
    wait_until(lambda: not any(c.open for c in cams.values()))
    assert all(c.closed == 1 for c in cams.values())


def test_cameras_keep_starts_the_runs_hold_and_an_episodes_camera_outlives_the_client(served):
    server, _ = served
    cams = server.cameras.cameras
    env = client(server)
    env.keep_cameras_open(["wrist"])  # an older client's list: the run holds them all anyway
    wait_until(lambda: all(c.open for c in cams.values()))
    listener = lambda *a: None  # noqa: E731  (an evidence episode streaming the pole camera)
    server.cameras.stream("pole", 5.0, listener)
    env.close()
    wait_until(lambda: not cams["wrist"].open)
    time.sleep(0.3)
    assert cams["pole"].open  # still recording
    server.cameras.unstream("pole", listener)  # the episode ends with no run: its camera is closed
    wait_until(lambda: not cams["pole"].open)


# -- each frame carries the state at its capture ---------------------------------------------------------------------------


def test_a_frame_is_posed_by_the_state_at_its_capture_not_the_latest(served):
    server, redis = served
    q_then, odom_then = np.array(Q), (1.0, 2.0, 0.5)
    q_now = q_then + np.array([0.3, 0.2, 0.0, 0.1, 0.0, -0.2, 0.0])
    odom_now = (1.6, 2.4, 1.1)
    grabbed = {}

    def on_grab():  # the robot as the frame is taken
        redis.values[K.JOINT_POSITIONS] = json.dumps(q_then.tolist())
        redis.values[K.BASE_POSE] = f"[{odom_then[0]}, {odom_then[1]}, {odom_then[2]}]"
        grabbed["thread"] = threading.get_ident()

    for c in server.cameras.cameras.values():
        c.on_grab = on_grab
    read = server.read_state

    def read_state():  # right after the capture's state is read, the robot moves on (the reply goes 0.3 s later)
        s = read()
        if grabbed.pop("thread", None) == threading.get_ident():
            redis.values[K.JOINT_POSITIONS] = json.dumps(q_now.tolist())
            redis.values[K.BASE_POSE] = f"[{odom_now[0]}, {odom_now[1]}, {odom_now[2]}]"
            time.sleep(0.3)
        return s

    server.read_state = read_state
    env = client(server)
    try:
        for cam in ("wrist", "pole"):
            rgbd, base = env.camera_frame(cam)
            latest = env.get_state()
            np.testing.assert_allclose(latest.arm_q, q_now, atol=1e-9)  # the robot has moved on since
            assert latest.base_pose.x == pytest.approx(odom_now[0])
            world_base = planar(*odom_then)
            want = world_base @ (ARM_MOUNT @ fr3.flange(q_then) if cam == "wrist" else POLE)
            np.testing.assert_allclose(rgbd.cam_to_world, want, atol=1e-9)
            assert (base.x, base.y, base.yaw) == pytest.approx(odom_then)
    finally:
        env.close()


def test_the_reply_carries_the_capture_state_and_a_frame_without_one_is_posed_by_the_latest(served):
    server, _ = served
    env = client(server)
    try:
        reply = env._frame_request("pole", 5.0)
        s = reply["state"]
        assert s["arm_q"] == pytest.approx(Q) and s["odom_pose"] == pytest.approx([1.0, 2.0, 0.5])
        assert s["mocap_pose"] is not None and s["t"] == pytest.approx(time.time(), abs=2.0)
        old = {k: v for k, v in reply.items() if k != "state"}  # an older server's frame
        assert env.capture_state(old).base_pose == env.get_state().base_pose
    finally:
        env.close()


# -- frames off the state stream ------------------------------------------------------------------------------------------


def test_frames_come_on_their_own_channel_while_the_state_keeps_flowing(served):
    server, _ = served
    for c in server.cameras.cameras.values():
        c.small = False  # ~2 MB a frame
    env = client(server)
    sent = []
    send = env._send
    env._send = lambda m: (sent.append(m.get("op")), send(m))[1]
    try:
        assert env._frames is not None
        env.raw_state()
        worst, n, stop = [0.0], [0], threading.Event()

        def watch():
            while not stop.wait(0.002):
                worst[0] = max(worst[0], env.state_age())

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end:
            rgbd = env.get_camera_rgbd("wrist" if n[0] % 2 else "pole")
            assert rgbd.rgb.shape == (480, 640, 3)
            n[0] += 1
        stop.set()
        watcher.join()
        assert n[0] >= 5
        assert P.RGBD not in sent  # nothing asked on the state's connection
        assert worst[0] < 0.1  # the 100 Hz state never held up behind a frame
    finally:
        env.close()


def test_an_older_client_still_gets_frames_on_its_connection(served):
    server, _ = served
    with connect(server.url, max_size=None) as ws:
        hello = unpack(ws.recv(timeout=5))
        assert hello["frames"] == P.FRAMES_PATH
        ws.send(pack({"op": P.RGBD, "id": 7, "camera": "pole"}))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            m = unpack(ws.recv(timeout=5))
            if m.get("type") == P.RGBD:
                assert m["id"] == 7 and m["ok"] and m["state"]["arm_q"] == pytest.approx(Q)
                break
        else:
            pytest.fail("no frame")


def test_the_frames_channel_takes_rgbd_only(served):
    server, _ = served
    with connect(server.url + P.FRAMES_PATH, max_size=None) as ws:
        assert unpack(ws.recv(timeout=5))["side"] == "frames"
        ws.send(pack({"op": P.ARM_JOINTS, "id": 1, "q": Q}))
        m = unpack(ws.recv(timeout=5))
        assert m["type"] == P.ERROR and "rgbd only" in m["message"]


# -- a refused motion command faults the run -------------------------------------------------------------------------------


def test_a_refused_command_raises_at_the_next_tick_with_the_servers_message(served):
    server, _ = served
    env = client(server)
    try:
        env.raw_state()
        env.set_base_target(env.get_state().base_pose, (0.05, 0.05, 0.1))  # accepted
        env.wait_for_next_tick(0.2)
        from chefbot.onboard.robot_io import NotLocalized

        def refuse(*a, **k):
            raise NotLocalized("the base driver is not running: base target refused")

        server.robot.base_target_odom = refuse
        env.set_base_target(env.get_state().base_pose, (0.05, 0.05, 0.1))
        wait_until(lambda: env.refused is not None)
        with pytest.raises(CommandRefused, match="base_target_odom: NotLocalized: the base driver is not running"):
            env.wait_for_next_tick(0.01)
        env.wait_for_next_tick(0.01)  # raised once
    finally:
        env.close()


def test_an_older_servers_error_without_its_op_still_counts_when_it_names_a_command():
    from chefbot.environments.real.env import _refused_op

    assert _refused_op({"message": "base_target_odom: NotLocalized: refused"}) == P.BASE_TARGET_ODOM
    assert _refused_op({"op": P.GRIPPER_GRASP, "message": "x"}) == P.GRIPPER_GRASP
    assert _refused_op({"message": "another client is connected"}) is None
    assert _refused_op({"message": "cameras_keep: KeyError: 'nope'"}) is None


def test_a_refused_base_target_faults_the_real_hosts_run(served, tmp_path):
    from chefbot.environments.real.host import RealHost, RobotFault
    from chefbot.onboard.robot_io import NotLocalized

    server, redis = served
    arm = Arm(redis)
    robot = embodiments.load("tidybot_fr3")
    env = client(server)
    host = None
    try:
        wait_until(lambda: env.localization().live)

        def refuse(*a, **k):
            raise NotLocalized("the base driver is not running: base target refused")

        server.robot.base_target_odom = refuse
        host = RealHost(robot, robot.speed("normal"), tmp_path, confirm=False, env=env,
                        log=lambda *a: None, base=True)  # fmt: skip
        host.start_here()
        with pytest.raises(RobotFault, match="base target refused"):
            for _ in range(40):
                host.step([0.05, 0.0, 0.0], "base")
        assert isinstance(host.fault, CommandRefused) and "NotLocalized" in str(host.fault)
    finally:
        if host is not None:
            host.close()
        else:
            env.close()
        arm.stop()
