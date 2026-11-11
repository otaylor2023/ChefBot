"""Evidence episodes on the stand-in robot (onboard/sim.py SimRobot: the real onboard server, fake drivers and fake
cameras): the robot computer records, the laptop's robot layer logs, fetch copies (docs/evidence.md)."""

import json
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from chefbot.environments.real import evidence as E
from chefbot.environments.real.env import RealEnv
from chefbot.interface import fr3
from chefbot.onboard import evidence as OE
from chefbot.onboard import keys as K
from chefbot.onboard.sim import SimRobot

Q = [0.0, -0.75, 0.0, -2.16, 0.0, 1.41, 0.785]
ARM_MOUNT = np.eye(4)
ARM_MOUNT[2, 3] = 0.335
POLE = np.array([[-0.316, -0.156, 0.936, -0.255], [-0.949, 0.039, -0.314, 0.277], [0.013, -0.987, -0.160, 1.025], [0, 0, 0, 1]])
MOUNTS = {"wrist": {"parent": "flange", "T": np.eye(4)}, "pole": {"parent": "base", "T": POLE}}
FFMPEG = OE.find_ffmpeg()


class Arm:
    """The arm driver: joints with sensor noise (it publishes), until stopped."""

    def __init__(self, redis):
        self.stopped = threading.Event()
        rng = np.random.default_rng(0)

        def run():
            while not self.stopped.wait(0.002):
                redis.values[K.JOINT_POSITIONS] = json.dumps((np.array(Q) + rng.normal(0, 1e-5, 7)).tolist())
                redis.values[K.JOINT_VELOCITIES] = json.dumps([0.0] * 7)
                redis.values[K.GRIPPER_CURRENT_WIDTH] = "0.08"

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stopped.set()
        self.thread.join()


@pytest.fixture
def robot(tmp_path):
    sim = SimRobot(evidence_dir=tmp_path / "robot_evidence", evidence={"orphan_s": 600})
    arm = Arm(sim.redis)
    yield sim
    arm.stop()
    sim.close()


def connect(sim, **kw) -> RealEnv:
    return RealEnv(sim.url, np.eye(4), cameras={k: dict(v) for k, v in MOUNTS.items()}, flange_in_base=lambda q: ARM_MOUNT @ fr3.flange(q), **kw)


def finished(sim, episode_id, timeout_s=60.0) -> dict:
    d = sim.server.evidence.root / episode_id
    deadline = time.monotonic() + timeout_s
    while not (d / OE.FILES).exists():
        assert time.monotonic() < deadline, "the episode's files were never finished"
        time.sleep(0.05)
    return json.loads((d / OE.ROBOT_META).read_text())


def lines(p) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


@pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")
def test_an_episode_records_both_cameras_and_the_state_at_their_rates(robot, tmp_path):
    env = connect(robot)
    try:
        st = env.episode_begin("ep-001", note="look around")
        assert st["open"] and st["id"] == "ep-001"
        t0 = time.monotonic()
        while time.monotonic() - t0 < 4.0:  # a skill meanwhile: commands and frames as usual
            env.set_arm_joint_targets(np.array(Q))
            frame = env.get_camera_rgbd("wrist")
            assert frame.rgb.shape == (480, 640, 3)
            time.sleep(0.1)
        st = env.episode_end("ep-001", reason="ok")
        assert st["state"] in ("finishing", "finished")
    finally:
        env.close()
    meta = finished(robot, "ep-001")
    d = robot.server.evidence.root / "ep-001"
    dur = meta["end"]["t"]
    rows = lines(d / "robot.jsonl")
    assert 13.0 <= len(rows) / dur <= 16.0, len(rows) / dur  # 15 Hz
    assert rows[-1]["arm_q"] is not None and rows[-1]["arm_q_cmd"] is not None and rows[-1]["gripper_width_m"] == 0.08
    frames = lines(d / "video" / "frames.jsonl")
    for cam in ("wrist", "pole"):
        mine = [f for f in frames if f["camera"] == cam]
        rate = len(mine) / dur
        assert 7.5 <= rate <= 12.0, (cam, rate)  # ~10 Hz (the first frames wait for the camera to open)
        assert [f["i"] for f in mine] == list(range(len(mine)))
        assert np.asarray(mine[0]["K"]).shape == (3, 3) and np.asarray(mine[0]["cam_to_driver_odom"]).shape == (4, 4)
        assert meta["counts"]["cameras"][cam]["drops"] == 0 and meta["video"][f"{cam}_rgb"]["frames"] == len(mine)
        for kind in ("rgb.mp4", "depth.mkv"):
            assert (d / "video" / f"{cam}_{kind}").stat().st_size > 10_000
    # the wrist's pose, as RealEnv places it: through the arm's joints and mount (the base at its odometry)
    w = next(f for f in frames if f["camera"] == "wrist")
    want = OE._planar(*w["odom_pose"]) @ ARM_MOUNT @ fr3.flange(np.array(w["arm_q"]))
    assert np.allclose(w["cam_to_driver_odom"], want, atol=1e-4)
    # depth: 16-bit millimetres, lossless (the fake scene's block is at 0.5 m)
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(d / "video" / "pole_depth.mkv"), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "gray16le", "-"], capture_output=True, check=True).stdout  # fmt: skip
    depth = np.frombuffer(raw, "<u2").reshape(480, 640)
    assert (np.abs(depth[240].astype(int) - 500) <= 10).sum() >= 60  # the block, to the millimetre
    assert depth[0, 0] == 0 and abs(int(depth[100, 600]) - 925) <= 10  # no data stays 0; the plane (0.8 + 0.6 * 100 / 480 m)
    files = json.loads((d / OE.FILES).read_text())["files"]
    assert {"robot.jsonl", "events.jsonl", "onboard.json", "video/frames.jsonl", "video/wrist_rgb.mp4", "video/pole_depth.mkv"} <= set(files)
    kinds = [e["kind"] for e in lines(d / "events.jsonl")]
    assert kinds[0] == "begin" and "end" in kinds


def test_a_full_queue_drops_frames_and_counts_them_and_nothing_waits(robot, tmp_path, monkeypatch):
    """A writer that can't keep up (a slow disk): its queue fills, frames are dropped and counted; the state stream,
    the state rows and the commands go on at their rates, and a client's frame comes at once."""
    slow = OE._CameraWriter._write

    def write(self, *a):
        time.sleep(0.6)
        slow(self, *a)

    monkeypatch.setattr(OE._CameraWriter, "_write", write)
    robot.server.evidence.cfg["queue_frames"] = 2
    env = connect(robot)
    try:
        env.episode_begin("ep-slow")
        time.sleep(1.0)
        seq0, t0 = env.raw_state()["seq"], time.monotonic()
        lat = []
        while time.monotonic() - t0 < 2.5:  # commands only (a frame on the link delays states anyway, episode or not)
            q = np.array(Q) + np.random.default_rng().normal(0, 1e-3, 7)
            t = time.monotonic()
            env.set_arm_joint_targets(q)
            while json.loads(robot.redis.values.get(K.JOINT_GOAL_POSITION, "[]") or "[]") != q.tolist():
                time.sleep(0.0005)
            lat.append(time.monotonic() - t)
            time.sleep(0.02)
        states = (env.raw_state()["seq"] - seq0) / (time.monotonic() - t0)
        frame_s = []
        for _ in range(5):
            t = time.monotonic()
            env.get_camera_rgbd("pole")
            frame_s.append(time.monotonic() - t)
        env.episode_end("ep-slow")
    finally:
        env.close()
    meta = finished(robot, "ep-slow")
    drops = {c: v["drops"] for c, v in meta["counts"]["cameras"].items()}
    assert all(n > 5 for n in drops.values()), drops
    rows = lines(robot.server.evidence.root / "ep-slow" / "robot.jsonl")
    assert len(rows) / meta["end"]["t"] >= 13.0
    assert states >= 45.0, states  # the 50 Hz state stream
    assert max(lat) < 0.1 and np.median(lat) < 0.02, (max(lat), np.median(lat))  # commands reach the drivers at once
    assert max(frame_s) < 0.5, max(frame_s)  # a client's frame: the stream's next one


def test_an_episode_outlives_the_client_and_the_side_channel_ends_it(robot, tmp_path):
    folder = tmp_path / "laptop" / "ep-002"
    st = E.begin(folder, "ep-002", note="the link will drop", url=robot.url)  # the side channel, no run connected
    assert st["open"] and json.loads((folder / E.EPISODE_FILE).read_text())["id"] == "ep-002"
    env = connect(robot)  # a run's client, beside the side channel
    env.set_arm_joint_targets(np.array(Q))
    env.close()  # the link drops
    time.sleep(1.0)
    assert E.status(robot.url)["open"]  # still recording
    st = E.end(folder, reason="fail", url=robot.url)
    assert st["end"]["reason"] == "fail"
    finished(robot, "ep-002")
    d = robot.server.evidence.root / "ep-002"
    rows = lines(d / "robot.jsonl")
    assert any(r["client"] for r in rows) and not rows[-1]["client"]  # recorded with and without the client
    kinds = [e["kind"] for e in lines(d / "events.jsonl")]
    assert "client_connected" in kinds and "client_gone" in kinds and "halted" in kinds  # the disconnect held the robot
    assert json.loads((folder / E.EPISODE_FILE).read_text())["end"]["reason"] == "fail"


def test_begin_ends_an_open_episode_and_an_orphan_ends_itself(robot, tmp_path):
    with E.EvidenceChannel(robot.url) as ch:
        assert ch.request("episode_begin", episode="ep-a", meta={})["ok"]
        reply = ch.request("episode_begin", episode="ep-b", meta={})
        assert reply["ok"] and reply["episode"]["id"] == "ep-b"
        assert not ch.request("episode_begin", episode="../x", meta={})["ok"]  # ids are plain names
        assert not ch.request("episode_begin", episode="ep-a", meta={})["ok"]  # an existing one isn't overwritten
    assert finished(robot, "ep-a")["end"]["reason"] == "superseded by ep-b"
    robot.server.evidence.cfg["orphan_s"] = 0.5  # no client and no episode op for this long: it ends
    assert finished(robot, "ep-b", timeout_s=10)["end"]["reason"] == "orphaned"


@pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync")
def test_fetch_copies_small_files_first_then_video_verified_and_resumes(robot, tmp_path):
    with E.EvidenceChannel(robot.url) as ch:
        ch.request("episode_begin", episode="ep-003", meta={})
        with pytest.raises(OE.NotReady):
            OE.fetch("ep-003", str(robot.server.evidence.root), tmp_path / "dest", host=None, log=lambda *a: None)
        time.sleep(1.5)
        ch.request("episode_end", episode="ep-003")
    robot_dir = str(robot.server.evidence.root)
    dest = tmp_path / "laptop" / "ep-003"
    (dest).mkdir(parents=True)
    (dest / "commands.jsonl").write_text('{"op": "act"}\n')  # the laptop's own files stay
    r = OE.fetch("ep-003", robot_dir, dest, host=None, video=False, wait_s=30, log=lambda *a: None)
    assert (dest / "robot.jsonl").exists() and (dest / OE.FILES).exists() and not (dest / "video").exists() and not r["verified"]
    big = max((p for p in (robot.server.evidence.root / "ep-003").rglob("*") if p.is_file()), key=lambda p: p.stat().st_size)
    rel = big.relative_to(robot.server.evidence.root / "ep-003")
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    (dest / rel).write_bytes(big.read_bytes()[: big.stat().st_size // 2])  # an interrupted copy
    r = OE.fetch("ep-003", robot_dir, dest, host=None, log=lambda *a: None)
    assert r["verified"] and (dest / rel).read_bytes() == big.read_bytes()
    assert (dest / "commands.jsonl").read_text() == '{"op": "act"}\n'
    assert (robot.server.evidence.root / "ep-003").exists()  # kept by default
    r = OE.fetch("ep-003", robot_dir, dest, host=None, delete=True, log=lambda *a: None)
    assert r["deleted"] and not (robot.server.evidence.root / "ep-003").exists()


def test_the_robot_layer_logs_commands_and_events_into_the_open_episode(tmp_path):
    """RealHost on a fake robot with an episode's laptop folder: every accepted command (a row repeated as a hold only
    once), the gripper's, a SafetyStop's halt, the run's start and end, and a host row per control step."""
    from chefbot import embodiments
    from chefbot.environments.real.host import RealHost
    from chefbot.tests.onboard.test_real_host import FakeRobot, arm_row

    folder = tmp_path / "ep-004"
    folder.mkdir()
    (folder / E.EPISODE_FILE).write_text(json.dumps({"id": "ep-004", "wall_t0": time.time()}))
    robot = embodiments.load("tidybot_fr3")
    h = RealHost(robot, robot.speed("fast", use_base=False), tmp_path / "run", confirm=False, env=FakeRobot(), log=lambda *a: None,
                 evidence=folder, run="run-1")  # fmt: skip
    h.start_here()
    try:
        F = np.array(h.proprio()["flange_pose_odom"])
        for _ in range(3):
            h.step(arm_row(F, dz=0.01), "arm")  # the same row three times: one command
        h.step(arm_row(F, dz=0.02), "arm")
        h.gripper_grasp(0.05, 30.0)
        bad = np.array(Q)
        bad[0] = 1.8  # joint 1 swung round: the arm through the pole (the guard refuses it at the keep-out)
        with pytest.raises(RuntimeError, match="halted"):
            for _ in range(200):
                h.step([*bad, 1.0], "joints")
    finally:
        h.close()
    cmds = lines(folder / "commands.jsonl")
    acts = [c for c in cmds if c["op"] == "act_arm"]
    assert len(acts) == 2 and acts[0]["payload"]["row"] != acts[1]["payload"]["row"] and acts[0]["result"] == "ok"
    assert acts[0]["run"] == "run-1"
    assert any(c["op"] == "gripper_grasp" and c["payload"]["force"] == 30.0 for c in cmds)
    joints = [c for c in cmds if c["op"] == "act_joints"]
    assert joints[0]["result"] == "ok" and joints[-1]["result"].startswith("halted") and "keep-out" in joints[-1]["result"]
    kinds = [e["kind"] for e in lines(folder / "events.jsonl")]
    assert kinds[0] == "run_start" and "safety_stop" in kinds and kinds[-1] == "run_end"
    host = lines(folder / "host.jsonl")
    assert len(host) > 5 and np.asarray(host[-1]["flange_pose_odom"]).shape == (4, 4) and host[-1]["run"] == "run-1"


def test_robot_rows_join_the_robots_state_with_the_laptops_poses(tmp_path):
    (tmp_path / "robot.jsonl").write_text("".join(json.dumps({"t": t, "arm_q": [t]}) + "\n" for t in (0.0, 0.1, 0.2, 0.3)))
    (tmp_path / "host.jsonl").write_text("".join(json.dumps({"t": t, "run": "r", "step": s, "base_pose_odom": [s, 0, 0]}) + "\n"
                                                 for t, s in ((0.05, 1), (0.25, 2))))  # fmt: skip
    rows = OE.robot_rows(tmp_path)
    assert [r["step"] for r in rows] == [None, 1, 1, 2] and rows[3]["base_pose_odom"] == [2, 0, 0]
