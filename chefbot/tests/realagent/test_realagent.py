"""The real agent's harness (chefbot/realagent) with a fake run_real (fake_run_real.py) and a fake Codex: no robot."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from chefbot.realagent import __main__ as RA
from chefbot.realagent import workspace as W
from chefbot.realagent.jobs import Jobs
from chefbot.realagent.server import Server, send_message, skill_list

FAKE = [sys.executable, "-u", str(Path(__file__).with_name("fake_run_real.py"))]


@pytest.fixture
def rig(tmp_path):
    root = tmp_path / "skills"
    for name in ("ask_knob/v1", "slow_stir/v1", "pour/v1"):
        (root / name).mkdir(parents=True)
        (root / name / "skill.yaml").write_text("name: x\n")
    run_dir = tmp_path / "run"
    ws = W.make(run_dir / "workspace", "Make pasta.")
    logs = []
    jobs = Jobs(ws, runner=FAKE, log=logs.append, skills_root=root)
    server = Server(run_dir, ws, jobs, log=logs.append).start()
    jobs.server_for_tests = server
    yield run_dir, ws, jobs
    jobs.close()
    server.close()


def robot(ws, *argv, timeout=60):
    r = subprocess.run([sys.executable, str(ws / "robot"), *argv], cwd=ws, capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def wait_for(cond, timeout=15.0):
    t = time.time() + timeout
    while time.time() < t:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_workspace_has_the_brief_the_tool_and_the_docs(tmp_path):
    ws = W.make(tmp_path / "ws", "Dump the pasta into the pan.")
    brief = (ws / "AGENTS.md").read_text()
    assert "Dump the pasta into the pan." in brief and "./robot" in brief
    assert "talk" not in brief.lower() and "reply" not in brief.lower()  # the agent learns of the person's channel only from a message
    assert (ws / "robot").stat().st_mode & 0o100
    assert "robot.act_arm" in (ws / "docs" / "robot_api.md").read_text()
    assert "K.gemini_points" in (ws / "docs" / "cookkit.md").read_text()
    assert (ws / "programs" / "example.py").exists()


def test_the_shrimp_pasta_task_goes_into_the_brief_with_the_skills(tmp_path):
    task = (RA.TASKS / "shrimp_pasta.md").read_text()
    ws = W.make(tmp_path / "ws", task)
    brief = (ws / "AGENTS.md").read_text()
    assert "Cook shrimp pasta al pomodoro" in brief and "All burners must be off when you finish." in brief
    assert brief.index("## The task") < brief.index("## How you act") < brief.index("## The skills") < brief.index("## The robot")
    for skill in ("stove_controls/v1", "open_fridge/fr3_fridge1_v163_stock", "pick_up/fridge_bowl_v1", "pour/bowl_v1",
                  "stir/spoon_v1", "sieve_dump/v1"):
        assert skill in brief
        from chefbot import skills

        skills.load(skill)  # every skill the brief names is registered


def test_skill_list_offers_the_real_skills():
    from chefbot.realagent.server import AGENT_SKILLS

    names = {s["skill"] for s in skill_list()}
    assert names == set(AGENT_SKILLS)  # every listed skill is registered, chefbot-v1, real
    assert "sieve_dump/v1" in names and "stove_controls/v1" in names
    assert "hand_eye_check/v1" not in names and "open_fridge/fr3_fridge1_v163" not in names


def test_a_skill_runs_in_the_background_and_its_end_is_a_notice(rig):
    run_dir, ws, jobs = rig
    out = robot(ws, "skill", "pour/v1", '{"variant": "thick", "angle_deg": 120}', "--no-start-at")
    assert "job 1 started" in out
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    out = robot(ws, "status")
    assert "[job 1 ended: returned after" in out and '"variant": "thick"' in out and '"angle_deg": 120' in out
    assert jobs.jobs[0].returned["no_start_at"] is True
    assert "[job 1 ended" not in robot(ws, "status")  # a notice is given once


def test_one_job_at_a_time(rig):
    run_dir, ws, jobs = rig
    robot(ws, "skill", "slow_stir/v1")
    out = robot(ws, "skill", "pour/v1")
    assert "error: job 1" in out and "is running" in out
    robot(ws, "stop")


def test_stop_ends_the_running_job(rig):
    run_dir, ws, jobs = rig
    robot(ws, "skill", "slow_stir/v1")
    time.sleep(0.8)
    assert "job 1 stopped" in robot(ws, "stop")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    assert jobs.jobs[0].end == "stopped"
    assert "nothing running" in robot(ws, "stop")


def test_a_skills_review_reaches_the_agent_and_its_answer_reaches_the_skill(rig):
    run_dir, ws, jobs = rig
    robot(ws, "skill", "ask_knob/v1")
    out = robot(ws, "wait", "1", "--timeout", "20")
    assert "waiting for a review" in out
    assert wait_for(lambda: jobs.jobs[0].reviews_seen)  # the notice: in that wait's answer or the next
    out += robot(ws, "status")
    assert "asks: Is the knob in the hand?" in out and "retry, return" in out and "pole.png" in out
    rid = jobs.open_reviews()[0]["review"]
    assert "this review takes retry, return" in robot(ws, "review", rid, "approve")
    assert "answered review" in robot(ws, "review", rid, "retry")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    assert jobs.jobs[0].returned == {"ok": True, "answer": "retry"}


def test_a_program_runs_as_a_skill_folder_with_the_kit(rig):
    run_dir, ws, jobs = rig
    (ws / "programs" / "helper.py").write_text("X = 1\n")
    out = robot(ws, "run", "programs/example.py", '{"thing": "the pot"}', "--arm-only")
    assert "job 1 started" in out
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    r = jobs.jobs[0].returned
    assert r["ok"] and {"main.py", "cookkit.py", "skill.yaml", "helper.py"} <= set(r["files"])
    assert r["args"] == {"thing": "the pot"} and r["arm_only"] is True
    assert "error" in robot(ws, "run", "/etc/hosts")  # only programs in the workspace


def test_the_person_talks_first_and_the_agent_can_only_reply(rig):
    run_dir, ws, jobs = rig
    assert "unknown command reply" in robot(ws, "reply", "hello?")
    send_message(run_dir, "the sieve handle is hot, grab it further out")
    assert wait_for(lambda: any("message from the person" in n for n in jobs.notices))
    out = robot(ws, "status")
    assert "the sieve handle is hot" in out and "./robot reply" in out
    assert "sent" in robot(ws, "reply", "OK, gripping 3 cm further out")
    chat = (run_dir / "talk" / "chat.log").read_text()
    assert "person: the sieve handle is hot" in chat and "agent: OK, gripping 3 cm further out" in chat


def test_the_driver_resumes_the_agent_on_notices_until_done(rig, tmp_path, monkeypatch):
    run_dir, ws, jobs = rig
    codex = tmp_path / "fake_codex.py"
    codex.write_text(f'''import json, subprocess, sys
prompt = sys.argv[-1]
print(json.dumps({{"type": "thread.started", "thread_id": "t1"}}))
if "Read AGENTS.md" in prompt:
    cmd = ["skill", "pour/v1"]
elif "[job 1 ended" in prompt:
    cmd = ["done", "poured"]
else:
    cmd = ["status"]
out = subprocess.run([sys.executable, "robot", *cmd], capture_output=True, text=True).stdout
print(json.dumps({{"type": "item.completed", "item": {{"type": "reasoning", "text": "I should check the pan first."}}}}))
print(json.dumps({{"type": "item.completed", "item": {{"type": "command_execution", "command": "./robot " + " ".join(cmd), "aggregated_output": out, "exit_code": 0}}}}))
print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "turn over"}}}}))
print("a line that isn't json")
''')
    seen = []
    from chefbot.realagent.runlog import RunLog

    log = RunLog(run_dir, echo=False)
    jobs.log = jobs.server_for_tests.log = log
    monkeypatch.setattr(RA, "codex_cmd", lambda model, effort, thread, prompt: seen.append(prompt) or [sys.executable, str(codex), prompt])
    d = RA.Driver(run_dir, jobs, "m", "low", time.time() + 60, 10, log=log)
    assert d.run() == "done: poured"
    assert d.turns == 2 and "[job 1 ended: returned after" in seen[1]
    log.close()
    import re

    tr = (run_dir / "transcript.md").read_text()
    stamp = r"`\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d`"
    for title in ("turn 1: the prompt", "the agent thinks", "command (exit 0)", "the agent says", "turn 2: the prompt"):
        assert re.search(r"### " + stamp + " " + re.escape(title), tr), title
    assert "Read AGENTS.md" in tr and "I should check the pan first." in tr and "$ ./robot skill pour/v1" in tr
    assert "[job 1 ended: returned after" in tr  # the notice, in the second turn's prompt, in full
    events = [json.loads(x) for x in (run_dir / "codex_events.jsonl").read_text().splitlines()]
    assert all(re.fullmatch(stamp.strip("`"), e["t"]) for e in events)
    assert {e["turn"] for e in events} == {1, 2} and any(e.get("raw") == "a line that isn't json" for e in events)
    calls = [json.loads(x) for x in (run_dir / "robot_calls.jsonl").read_text().splitlines()]
    assert [c["request"]["cmd"] for c in calls] == ["skill", "done"] and all("t" in c and "ms" in c for c in calls)


def test_the_look_program_and_a_wrapped_program_load_as_skills(tmp_path):
    from chefbot import skills
    from chefbot.realagent.jobs import LOOK_PROGRAM

    look = skills.load(str(LOOK_PROGRAM))
    assert look.manifest["arm_only"] and look.sandboxed
    look.check("tidybot_fr3", None)  # no models: runs without the vision server
    ws = W.make(tmp_path / "ws", "x")
    jobs = Jobs(ws, runner=[sys.executable, "-c", "pass"], log=lambda *a: None)
    try:
        job = jobs.program(ws / "programs" / "example.py", {"thing": "pan"}, vision=False)
        d = Path(job.cmd[job.cmd.index("--skill") + 1])
        s = skills.load(str(d))
        assert s.args == {"thing": {"type": "string"}} or "thing" in s.args
        assert "gemini-robotics-er-2-preview" in s.models and "grounding-dino" not in s.models
    finally:
        jobs.close()


def _saved_look(job_out, base=(0.0, 0.0, 0.0)):
    """A look's checkpoint: a flat surface 0.5 m in front of a camera looking straight ahead along odom +x."""
    import numpy as np

    (job_out / "checkpoints").mkdir(parents=True, exist_ok=True)
    K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # camera z (ahead) = odom x, camera x (right) = odom -y
    T[:3, 3] = [0.1, 0.0, 0.8]
    depth = np.full((480, 640), 0.5)
    depth[:, 600:] = 0.0  # no depth at the right edge
    np.savez(job_out / "checkpoints" / "wrist.npz", depth=depth, K=K, cam_to_odom=T, base_pose_odom=np.array(base))


def test_a_pixel_of_a_look_gives_its_3d_point(tmp_path):
    import numpy as np

    from chefbot.realagent.jobs import point_in

    _saved_look(tmp_path, base=(1.0, 0.0, np.pi / 2))  # the base 1 m along odom x, facing odom +y
    p = point_in(tmp_path, "wrist", 320, 240)
    assert p["found"] and np.allclose(p["odom_xyz_m"], [0.6, 0.0, 0.8], atol=1e-3)
    assert np.allclose(p["root_xyz_m"], [0.0, 0.4, 0.8], atol=1e-3)  # from the base facing +y: 0.4 m to its left
    right = point_in(tmp_path, "wrist", 420, 240)  # 100 px right: 0.125 m to the camera's right (odom -y)
    assert np.allclose(right["odom_xyz_m"], [0.6, -0.125, 0.8], atol=1e-3)
    edge = point_in(tmp_path, "wrist", 610, 240)  # no depth within 6 px: widened to 25 px
    assert edge["found"] and edge["within_px"] == 25
    assert not point_in(tmp_path, "wrist", 635, 240)["found"]  # none within 25 px either
    with pytest.raises(ValueError):
        point_in(tmp_path, "pole", 320, 240)


def test_robot_point_answers_for_a_look_job(rig):
    run_dir, ws, jobs = rig
    robot(ws, "skill", "pour/v1")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    _saved_look(jobs.jobs[0].out)
    out = robot(ws, "point", "1", "wrist", "320", "240", "420", "240")
    d = json.loads(out[out.index('{\n "points"'):])
    assert [round(p["odom_xyz_m"][1], 3) for p in d["points"]] == [0.0, -0.125]
    assert "error" in robot(ws, "point", "1", "wrist", "320")


def test_the_look_program_saves_each_cameras_depth_for_point():
    import importlib.util

    import numpy as np

    from chefbot.realagent.jobs import LOOK_PROGRAM

    spec = importlib.util.spec_from_file_location("look_main", LOOK_PROGRAM / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = {}

    class R:
        def observe(self, cams):
            cam = {"rgb": np.zeros((480, 640, 3), np.uint8), "depth": np.full((480, 640), 0.5), "K": np.eye(3), "cam_to_odom": np.eye(4)}
            return {"cameras": {c: cam for c in cams}, "proprio": {"base_pose_odom": [0, 0, 0], "gripper_width_m": 0.07}}

        def save_image(self, name, img):
            pass

        def save_checkpoint(self, name, **arrays):
            saved[name] = arrays

    out = mod.run(R())
    assert out["ok"] and set(saved) == {"wrist", "pole"}
    assert set(saved["wrist"]) == {"depth", "K", "cam_to_odom", "base_pose_odom"}


def test_agent_can_supply_a_pixel_to_a_running_skill(rig):
    _, ws, jobs = rig
    robot(ws, "skill", "ask_knob/v1", '{"select":true}')
    assert "waiting for a review" in robot(ws, "wait", "1", "--timeout", "20")
    rid = jobs.open_reviews()[0]["review"]
    assert "outside" in robot(ws, "review", rid, "point", "--camera", "pole", "--pixel", "64", "0")
    assert "answered review" in robot(ws, "review", rid, "point", "--camera", "pole", "--pixel", "15", "9")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    assert jobs.jobs[0].returned["pixel"] == [15, 9]
    assert jobs.jobs[0].returned["camera"] == "pole"


# -- pausing and restarting ------------------------------------------------------------------------------------------


def test_a_pause_stops_the_job_and_refuses_the_robot_until_resume(rig):
    from chefbot.realagent.server import send_pause, send_resume

    run_dir, ws, jobs = rig
    assert "job 1 started" in robot(ws, "skill", "slow_stir/v1", "--no-start-at")
    send_pause(run_dir, "arm reflex, fixing it")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    assert jobs.jobs[0].end == "stopped" and jobs.paused["note"] == "arm reflex, fixing it"
    out = robot(ws, "skill", "pour/v1")
    assert "paused by the person" in out and "arm reflex" in out and len(jobs.jobs) == 1
    assert "paused by the person" in robot(ws, "done", "gave up")
    assert jobs.done is None
    assert "error" not in robot(ws, "status")  # looking at things still works
    send_resume(run_dir, "reset the reflex, arm is back at ready")
    assert wait_for(lambda: jobs.paused is None)
    out = robot(ws, "skill", "pour/v1")
    assert "[the run was paused and is resumed]" in out and "arm is back at ready" in out and "job 2 started" in out


def test_the_driver_holds_its_next_turn_while_paused(rig, tmp_path, monkeypatch):
    from chefbot.realagent.server import send_pause, send_resume

    run_dir, ws, jobs = rig
    codex = tmp_path / "fake_codex.py"
    codex.write_text('''import json, subprocess, sys
prompt = sys.argv[-1]
print(json.dumps({"type": "thread.started", "thread_id": "t1"}))
cmd = ["skill", "slow_stir/v1", "--no-start-at"] if "Read AGENTS.md" in prompt else ["done", "stirred"]
subprocess.run([sys.executable, "robot", *cmd], capture_output=True, text=True)
''')
    seen = []
    monkeypatch.setattr(RA, "codex_cmd", lambda model, effort, thread, prompt: seen.append((thread, prompt)) or [sys.executable, str(codex), prompt])
    d = RA.Driver(run_dir, jobs, "m", "low", time.time() + 120, 10, log=lambda *_: None)
    import threading

    end = []
    th = threading.Thread(target=lambda: end.append(d.run()), daemon=True)
    th.start()
    assert wait_for(lambda: jobs.current is not None)
    send_pause(run_dir, "fixing the arm")
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    time.sleep(1.5)
    assert len(seen) == 1 and not end  # no turn while paused
    send_resume(run_dir, "fixed")
    th.join(30)
    assert end == ["done: stirred"] and len(seen) == 2
    thread, prompt = seen[1]
    assert thread == "t1" and "[job 1 ended: stopped after" in prompt and "[the run was paused and is resumed]" in prompt
    state = json.loads((run_dir / "state.json").read_text())
    assert state["thread"] == "t1" and state["turns"] == 2


def test_a_restarted_harness_keeps_the_jobs_and_stops_a_leftover_one(tmp_path):
    root = tmp_path / "skills"
    for name in ("slow_stir/v1", "pour/v1"):
        (root / name).mkdir(parents=True)
        (root / name / "skill.yaml").write_text("name: x\n")
    ws = W.make(tmp_path / "run" / "workspace", "Make pasta.")
    a = Jobs(ws, runner=FAKE, log=lambda *_: None, skills_root=root)
    a.skill("pour/v1")
    assert wait_for(lambda: a.jobs[0].ended is not None)
    a.skill("slow_stir/v1", no_start_at=True)
    a._stop.set()  # the old harness dies without stopping its job
    b = Jobs(ws, runner=FAKE, log=lambda *_: None, skills_root=root)
    said = b.restore()
    assert [j.n for j in b.jobs] == [1, 2] and b.jobs[0].end == "returned"
    assert any("job 2" in s and "stopped now" in s for s in said)
    assert wait_for(lambda: a.jobs[1].proc.poll() is not None)  # the leftover run_real got its Ctrl-C
    assert b.skill("pour/v1").n == 3 and (ws / "jobs" / "03_skill_pour_v1").exists()
    assert b.current.n == 3 and b.get(1).out.name.startswith("01_")
    b.close()


def test_run_resume_continues_the_same_codex_thread(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    ws = W.make(run_dir / "workspace", "Make pasta.")
    (run_dir / "state.json").write_text(json.dumps({"thread": "t9", "turns": 7, "model": "m", "effort": "low", "seconds_left": 600}))
    (run_dir / "result.json").write_text(json.dumps({"end": "stopped by Ctrl-C"}))
    codex = tmp_path / "fake_codex.py"
    codex.write_text('import subprocess, sys\nsubprocess.run([sys.executable, "robot", "done", "ok"])\n')
    seen = []
    monkeypatch.setattr(RA, "codex_cmd", lambda model, effort, thread, prompt: seen.append((model, thread, prompt)) or [sys.executable, str(codex), prompt])
    monkeypatch.setattr(RA, "_env", lambda: None)
    real_jobs = RA.Jobs
    monkeypatch.setattr(RA, "Jobs", lambda ws, env=None, log=print, url=None: real_jobs(ws, runner=FAKE, env=env, log=log, url=url))
    a = RA.argparse.Namespace(resume=str(run_dir), model="gpt-6-astra", effort="medium", hours=2.0, max_turns=5,
                              model_given=False, effort_given=False, hours_given=False)
    assert RA.start(a, with_codex=True) == 0
    model, thread, prompt = seen[0]
    assert (model, thread) == ("m", "t9") and "[the harness restarted]" in prompt and "stopped by Ctrl-C" in prompt
    assert json.loads((run_dir / "result.json").read_text())["end"] == "done: ok"
    assert json.loads((run_dir / "state.json").read_text())["turns"] == 8
    assert "the harness restarted" in (run_dir / "transcript.md").read_text()


def test_the_chat_pane_talks_pauses_resumes_and_stops(rig):
    run_dir, ws, jobs = rig
    assert "job 1 started" in robot(ws, "skill", "slow_stir/v1", "--no-start-at")
    pane = subprocess.Popen([sys.executable, "-m", "chefbot.realagent", "chat", str(run_dir)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip

    def say(line):
        pane.stdin.write(line + "\n")
        pane.stdin.flush()

    say("/stop")
    assert wait_for(lambda: jobs.jobs[0].ended is not None) and jobs.jobs[0].end == "stopped"
    assert "stopped by the person" in jobs.jobs[0].reason
    say("hello robot")
    assert wait_for(lambda: any(m["text"] == "hello robot" for m in jobs.messages))
    assert "sent" in robot(ws, "reply", "hi, carrying on")
    say("/pause fixing the arm")
    assert wait_for(lambda: jobs.paused is not None) and jobs.paused["note"] == "fixing the arm"
    assert "paused by the person" in robot(ws, "skill", "pour/v1")
    say("/resume fixed it")
    assert wait_for(lambda: jobs.paused is None)
    time.sleep(1.0)
    say("/quit")
    out = pane.communicate(timeout=10)[0]
    assert "you: hello robot" in out and "AGENT: hi, carrying on" in out
    assert "PAUSED" in out and "resumed" in out


def test_run_opens_a_tmux_window_with_the_agent_above_and_the_chat_below(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(RA.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(RA.os, "execvp", lambda f, argv: calls.append(argv))
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setattr(RA.sys, "argv", ["x", "run", "--task", "shrimp_pasta"])
    a = RA.argparse.Namespace(resume=None, dir=str(tmp_path / "r1"))
    assert RA.in_tmux(a) == 0
    new = next(c for c in calls if "new-session" in c)
    split = next(c for c in calls if "split-window" in c)
    assert "run --task shrimp_pasta --plain" in new[-1] and "--resume" in new[-1]  # the harness, and how to carry on
    assert split[-1].endswith(f"chefbot.realagent chat {tmp_path / 'r1'}")
    assert calls[-1][:2] == ["tmux", "attach"]


def test_codex_never_asks_for_approval_new_or_resumed():
    for thread in (None, "t1"):
        cmd = RA.codex_cmd("gpt-6-astra", "medium", thread, "go")
        assert 'approval_policy="never"' in cmd and cmd[cmd.index('approval_policy="never"') - 1] == "-c"


def test_jobs_run_at_normal_speed_unless_the_skill_or_the_agent_says(tmp_path):
    root = tmp_path / "skills"
    for name, yml in (("plain/v1", "name: x\n"), ("own/v1", "name: x\nreal:\n  speed: medium\n")):
        (root / name).mkdir(parents=True)
        (root / name / "skill.yaml").write_text(yml)
    ws = W.make(tmp_path / "ws", "x")
    j = Jobs(ws, runner=[sys.executable, "-c", "pass"], log=lambda *_: None, skills_root=root)

    def speed_of(job):
        assert wait_for(lambda: job.proc.poll() is not None)
        j._finish(job) if job.ended is None else None
        c = job.cmd
        return c[c.index("--speed") + 1] if "--speed" in c else None

    assert speed_of(j.skill("plain/v1")) == "normal"
    assert speed_of(j.skill("own/v1")) is None  # run_real takes the manifest's real.speed
    assert speed_of(j.skill("plain/v1", speed="slow")) == "slow"
    assert speed_of(j.go("stove_front")) == "normal" and speed_of(j.ready()) == "normal"
    prog = ws / "programs" / "p.py"
    prog.write_text("def run(robot):\n    return {}\n")
    assert speed_of(j.program(prog)) == "normal"
    assert "speed: normal" in next((ws / ".programs" / "program").glob("*/skill.yaml")).read_text()
    j.close()


def test_timers_show_on_every_answer_fire_as_notices_and_wake_a_wait(rig):
    run_dir, ws, jobs = rig
    jobs.deadline = time.time() + 3600
    out = robot(ws, "timer", "pasta", "0.03", "rigatoni in")
    assert out.splitlines()[0].startswith("[") and "timers: pasta 0m0" in out.splitlines()[0] and "h" in out.splitlines()[0] and "m left" in out
    assert "timer pasta: 0.03 min" in out
    out = robot(ws, "wait", "--timeout", "30")  # nothing running: until the timer is up
    assert "[timer pasta] is up" in out and "rigatoni in" in out
    assert "timers: none" in robot(ws, "timers")
    robot(ws, "timer", "sauce", "5")
    assert "timer sauce cancelled" in robot(ws, "timer", "sauce", "off")
    assert "error" in robot(ws, "timer", "x", "-1")
    robot(ws, "timer", "shrimp", "3")
    again = Jobs(ws, runner=FAKE, log=lambda *_: None)  # a restarted harness keeps the timers
    assert "shrimp" in again.timers
    again.close()


def test_a_timer_wakes_the_agent_after_its_turn_ended(rig, tmp_path, monkeypatch):
    run_dir, ws, jobs = rig
    codex = tmp_path / "fake_codex.py"
    codex.write_text('''import json, subprocess, sys
prompt = sys.argv[-1]
print(json.dumps({"type": "thread.started", "thread_id": "t1"}))
cmd = ["timer", "pasta", "0.03"] if "Read AGENTS.md" in prompt else ["done", "drained"]
subprocess.run([sys.executable, "robot", *cmd], capture_output=True, text=True)
''')
    seen = []
    monkeypatch.setattr(RA, "codex_cmd", lambda model, effort, thread, prompt: seen.append(prompt) or [sys.executable, str(codex), prompt])
    d = RA.Driver(run_dir, jobs, "m", "low", time.time() + 120, 10, log=lambda *_: None)
    assert d.run() == "done: drained"
    assert len(seen) == 2 and "[timer pasta] is up" in seen[1]
    assert seen[0].startswith("[") and "left" in seen[0].splitlines()[0]  # every prompt starts with the clock


def test_jobs_use_the_given_robot_url_wait_between_jobs_and_programs_get_a_long_budget(tmp_path):
    root = tmp_path / "skills"
    (root / "plain/v1").mkdir(parents=True)
    (root / "plain/v1/skill.yaml").write_text("name: x\n")
    ws = W.make(tmp_path / "ws", "x")
    j = Jobs(ws, runner=[sys.executable, "-c", "pass"], log=lambda *_: None, skills_root=root, url="ws://127.0.0.1:18765")
    a = j.skill("plain/v1")
    assert a.cmd[a.cmd.index("--url") + 1] == "ws://127.0.0.1:18765"
    assert wait_for(lambda: a.ended is not None)
    t_end = a.ended
    prog = ws / "programs" / "p.py"
    prog.write_text("def run(robot):\n    return {}\n")
    b = j.program(prog)
    assert b.started - t_end >= 2.9  # the last job's connection let go first
    import yaml

    m = yaml.safe_load(next((ws / ".programs" / "program").glob("*/skill.yaml")).read_text())
    assert m["real"]["control_steps"] == 9000
    j.close()


def test_go_keep_arm_moves_only_the_base(rig):
    run_dir, ws, jobs = rig
    assert "job 1 started" in robot(ws, "go", "stove_right", "--keep-arm")
    cmd = jobs.jobs[0].cmd
    assert "--keep-arm" in cmd and "ready/v1" not in cmd and cmd[cmd.index("--start-at") + 1] == "stove_right"
    assert wait_for(lambda: jobs.jobs[0].ended is not None)
    robot(ws, "go", "stove_left")  # tucked (run_real readies before the drive), left tucked: no ready/v1 after
    assert "ready/v1" not in jobs.jobs[1].cmd and "--keep-arm" not in jobs.jobs[1].cmd


def test_run_real_skips_ready_with_keep_arm():
    src = (Path(__file__).resolve().parents[2] / "runtime" / "run_real.py").read_text()
    assert '"--keep-arm"' in src and "a.start_at and not a.keep_arm" in src


def test_run_real_keeps_the_arm_tucked_for_an_older_harness_go():
    src = (Path(__file__).resolve().parents[2] / "runtime" / "run_real.py").read_text()
    assert 'if a.skill.strip("/") == "ready/v1":' in src and "a.ready = True" in src  # ready is the high ready
    assert "chefbot/realagent/programs/look/realagent" in src


def test_ready_is_the_high_ready_and_ready_v1_is_not_offered(rig):
    run_dir, ws, jobs = rig
    robot(ws, "ready")
    cmd = jobs.jobs[0].cmd
    assert "--ready" in cmd and "ready/v1" not in cmd and str(jobs.jobs[0].cmd[cmd.index("--skill") + 1]).endswith("look/realagent")
    assert "ready/v1" not in {s["skill"] for s in skill_list()}


def test_every_robot_action_reminds_the_agent_of_its_plan(rig):
    run_dir, ws, jobs = rig
    out = robot(ws, "skill", "pour/v1", "--no-start-at")
    assert "[plan]" in out and "notes.md" in out
    assert "[plan]" not in robot(ws, "status")  # only actions
