"""The agent runtime (chefbot/agent_runtime) on the real host's robot layer over a fake robot (no simulator): an agent-v1
agent calling a chefbot-v1 skill while a monitor sends it events; a caller's commands refused while its callee holds
the robot; cancelling a call holds the robot where it is; a tick-v1 agent with an action, a guard and an async model
call (stubbed); the robot dropping off and coming back (robot_offline / robot_online, the episode going on); the
runtime running from a copy of its folder."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from chefbot import embodiments
from chefbot.agent_runtime import programs as P
from chefbot.agent_runtime import run_agent
from chefbot.interface.types import EnvState, Pose2D

HERE = Path(__file__).resolve().parent
PROGRAMS = HERE / "programs"
RUNTIME = HERE.parents[1] / "agent_runtime"
READY = np.array([0.0, -0.75, 0.0, -2.16, 0.0, 1.41, 0.785])


class FakeRobot:
    """An Env whose arm follows its joint targets at once, on the wall clock; its link can be dropped (`lost`)."""

    def __init__(self):
        self.t0 = time.monotonic()
        self.q, self.width, self.closed = READY.copy(), 0.08, False
        self.camera_mounts = {}
        self.lost_at = None  # monotonic time the link dropped (no fresh state since)

    def state_age(self) -> float:
        return 0.0 if self.lost_at is None else time.monotonic() - self.lost_at

    def get_state(self) -> EnvState:
        return EnvState(Pose2D(0.0, 0.0, 0.0), np.zeros(3), False, time.monotonic() - self.t0, self.q.copy(), np.zeros(7),
                        self.width, self.closed)  # fmt: skip

    def set_arm_joint_targets(self, q):
        if self.lost_at is None:
            self.q = np.asarray(q, dtype=float).copy()

    def set_base_target(self, pose, max_vel):
        return True

    def set_base_velocity(self, *a, **k):
        pass

    def set_gripper(self, closed):
        self.closed = float(closed) >= 0.5

    def gripper_move(self, width, speed):
        self.width = float(width)

    def gripper_grasp(self, speed, force):
        self.width = 0.0

    def wait_for_next_tick(self, dt):
        time.sleep(dt)

    def close(self):
        pass


@pytest.fixture
def robot():
    return embodiments.load("tidybot_fr3")


def real_host(robot, out: Path):
    from chefbot.environments.real.host import RealHost

    fake = FakeRobot()
    h = RealHost(robot, robot.speed("fast", use_base=False), out, confirm=False, env=fake, log=lambda *a: None)
    return h, fake


def run(robot, tmp_path, ref, args=None, setup=None, **kw):
    host, fake = real_host(robot, tmp_path / "out")
    if setup:
        setup(host, fake)
    try:
        r = run_agent(host, None, ref, tmp_path / "out", root=PROGRAMS, args=args, limits={"wall_s": 60}, log=lambda *a: None, **kw)
    finally:
        host.close()
    return r, fake


def test_programs_resolve_and_calls_are_checked():
    caller = P.load("agents/caller", PROGRAMS)
    assert caller.kind == "agent" and caller.interface == "agent-v1"
    assert caller.calls == {"nudge": "skills/nudge", "slow": "skills/slow_nudge", "watch": "skills/watch"}
    watch = P.load(caller.resolve("watch"), PROGRAMS)
    assert watch.kind == "monitor" and not watch.access()["moves"]
    nudge = P.load("skills/nudge", PROGRAMS)
    assert nudge.interface == "chefbot-v1" and nudge.access({"llm": False})["llm"] is False
    with pytest.raises(P.ProgramError):
        caller.resolve("ticker")
    with pytest.raises(P.ProgramError):
        P.check_call(P.load("agents/ticker", PROGRAMS), nudge, ["agents/ticker"])


def test_an_agent_calls_a_skill_while_a_monitor_sends_events(robot, tmp_path):
    r, _ = run(robot, tmp_path, "agents/caller", {"mode": "call"})
    assert r["end"] == "returned", r
    ret = r["returned"]
    assert ret["call"]["ok"] and ret["call"]["end"] == "returned", ret
    assert ret["call"]["returned"]["z1"] < ret["call"]["returned"]["z0"] - 0.02  # the skill moved the arm, through the layer
    assert "watching" in ret["events"] and ret["events"].count("moved") >= 3 and "done" in ret["events"], ret["events"]
    tree = [json.loads(line) for line in (tmp_path / "out" / "programs.jsonl").read_text().splitlines()]
    assert {t.get("ref") for t in tree if "start" in t} == {"agents/caller", "skills/watch", "skills/nudge"}
    log = [json.loads(line) for line in (tmp_path / "out" / "robot_log.jsonl").read_text().splitlines()]
    assert any(x["k"] == "step" and x["by"] == "skills/nudge" for x in log)  # the robot-side log: who held it
    assert any(x["k"] == "event" and x.get("type") == "moved" for x in log)


def test_the_caller_is_refused_while_its_callee_holds_the_robot(robot, tmp_path):
    r, _ = run(robot, tmp_path, "agents/caller", {"mode": "refused"})
    ret = r["returned"]
    assert ret["refused"] and "skills/slow_nudge holds the robot" in ret["refused"], ret
    assert ret["cancelled"]["end"] == "stopped"


def test_cancelling_a_call_holds_the_robot_where_it_is(robot, tmp_path):
    r, _ = run(robot, tmp_path, "agents/caller", {"mode": "cancel"})
    ret = r["returned"]
    assert ret["result"]["end"] == "stopped" and "cancelled by agents/caller" in ret["result"]["error"]
    # the move was under way (10 cm in 20 s), and after the cancel the arm stays where it was (not the move's end)
    z0 = ret["z_cancel"]
    assert abs(ret["z_after"] - z0) < 0.01 and abs(ret["z_later"] - ret["z_after"]) < 0.002, ret


def test_a_tick_agent_with_an_action_a_guard_and_an_async_model(robot, tmp_path, monkeypatch):
    from chefbot.runtime import models as M

    def fake_gemini(model, prompt, images, *a, **k):
        time.sleep(0.3)  # a model takes time; the loop keeps ticking
        return {"text": f"ok from {model}", "cost_usd": 0.001, "latency_s": 0.3}

    monkeypatch.setattr(M, "gemini", fake_gemini)
    ledger = M.Ledger(tmp_path / "ledger.jsonl", 1.0)
    r, fake = run(robot, tmp_path, "agents/ticker", {"guard_dz": -0.02}, ledger=ledger)
    ret = r["returned"]
    assert r["end"] == "returned", (r, (tmp_path / "out").glob("log_*"))
    assert ret["fired"] == "too_low", ret
    assert ret["arm"] == ["cancelled", "cancelled"], ret  # the guard cancelled the action in its scope: it held
    assert -0.10 < ret["dz"] < -0.015, ret  # stopped past the guard's line by its latency (a few ticks), far short of the target 15 cm down
    assert ret["answer"] == "ok from gemini-2.5-flash-lite"
    assert "guard.too_low" in ret["events"] and "action_ended" in ret["events"]
    assert ret["gripper"][0] == "succeeded" and abs(fake.width - 0.04) < 1e-9
    assert r["model_usd"] == pytest.approx(0.001)


def test_the_robot_going_offline_is_an_event_and_the_episode_goes_on(robot, tmp_path):
    def drop_link(host, fake):
        import threading

        def later():
            time.sleep(1.5)
            fake.lost_at = time.monotonic()  # no state from the robot: RealHost's control thread faults past 3 s
            time.sleep(5.0)
            fake.lost_at = None  # it answers again

        threading.Thread(target=later, daemon=True).start()

    r, _ = run(robot, tmp_path, "agents/caller", {"mode": "offline"}, setup=drop_link)
    ret = r["returned"]
    assert r["end"] == "returned", r
    assert ret["seen"][:2] == ["robot_offline", "robot_online"], ret
    assert ret["act_while_offline"] and ret["act_while_offline"].startswith("robot offline"), ret
    assert ret["after"]["ok"], ret  # control resumed: a skill moves the robot again
    assert [x["link"] for x in r["links"]] == ["offline", "online"]


def test_the_runtime_runs_from_a_copy_of_its_folder(robot, tmp_path):
    """The researcher's copy: the package folder alone, under another name, with its programs beside it."""
    ws = tmp_path / "ws"
    shutil.copytree(RUNTIME, ws / "my_runtime", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PROGRAMS, ws / "bundle")
    (ws / "bundle" / "bundle.yaml").write_text("version: 1\nagent: agents/caller\ntasks: {nudge: {run: agents/caller, args: {mode: call}}}\n")
    # a change of the researcher's own in its copy: the runtime it runs is the copy
    ep = ws / "my_runtime" / "episode.py"
    ep.write_text(ep.read_text().replace('LIMITS = {"wall_s": 300.0', 'LIMITS = {"copied": True, "wall_s": 300.0'))
    check = subprocess.run([sys.executable, "-m", "my_runtime", "check", "--bundle", "bundle", "--task", "nudge"], cwd=ws,
                           capture_output=True, text=True, timeout=120)  # fmt: skip
    assert check.returncode == 0 and "skills/watch: monitor" in check.stdout, check.stdout + check.stderr
    script = ws / "go.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(HERE.parents[2])!r})
        sys.path.insert(0, {str(HERE)!r})
        from test_agent_runtime import real_host
        from chefbot import embodiments
        import my_runtime
        from my_runtime.episode import LIMITS
        assert LIMITS["copied"] and my_runtime.__file__.startswith({str(ws)!r})
        robot = embodiments.load("tidybot_fr3")
        host, _ = real_host(robot, __import__("pathlib").Path("out"))
        try:
            r = my_runtime.run_agent(host, None, "agents/caller", "out", root="bundle", args={{"mode": "call"}}, log=lambda *a: None)
        finally:
            host.close()
        print(json.dumps({{"end": r["end"], "ok": r["returned"]["ok"]}}))
    """))
    p = subprocess.run([sys.executable, str(script)], cwd=ws, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == {"end": "returned", "ok": True}
