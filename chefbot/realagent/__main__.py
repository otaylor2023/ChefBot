"""The real agent: a Codex agent (GPT-6 Astra) with a shell and ./robot, running the real robot toward a goal: it calls
skills, runs its own programs on the robot API, drives on the kitchen map, looks, and answers skills' reviews. Like
agentic-skills-exploration's real agent, without its lab (no releases, no sim).

    python -m chefbot.realagent run --task shrimp_pasta            # chefbot/realagent/tasks/shrimp_pasta.md
        opens a tmux window: above, the agent live (what it's told, thinks, runs and says; the robot's jobs); below,
        the chat pane: type to the agent, /pause, /resume, /stop (--plain: no tmux, just the harness)
    python -m chefbot.realagent run --goal "Lift the sieve out of the pot and dump it into the frying pan" \\
        [--plan "path/to/ChefBot Demo Plan.md"] [--model gpt-6-astra] [--effort medium] [--hours 2]
    python -m chefbot.realagent serve --goal "..."     # the workspace and ./robot, no Codex: drive it yourself
    python -m chefbot.realagent talk RUN_DIR "..."     # the person at the robot, to the agent
    python -m chefbot.realagent pause RUN_DIR ["why"]  # the person: stop the job, hold the agent (e.g. to fix a reflex)
    python -m chefbot.realagent resume RUN_DIR ["what I did"]   # carry on: the agent is told, and looks first
    python -m chefbot.realagent run --resume RUN_DIR   # restart a run whose harness ended (Ctrl-C, a crash): the same
                                                       # Codex thread, workspace, jobs and logs

Before: the robot up (onboard/bringup/launch.sh), and on this computer environments/real/up.sh (the tunnel, the vision
server); the model keys in .env. Each robot job is a run_real episode (runtime/run_real.py) in the workspace's jobs/.
A run's folder: runs/realagent/<time>/ (workspace/: the agent's; talk/: the person's channel; codex_events.jsonl;
driver.log). Ctrl-C stops the agent and the running job (the robot holds where it is); run --resume carries on.
Paused time doesn't count against --hours.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from chefbot.realagent import workspace as W
from chefbot.realagent.jobs import REPO, Jobs
from chefbot.realagent.runlog import RunLog
from chefbot.realagent.server import Server, send_message, send_pause, send_resume

RUNS = REPO / "runs" / "realagent"
TASKS = Path(__file__).resolve().parent / "tasks"
FIRST = "Read AGENTS.md, then work toward the goal in it. ./robot --help lists the commands."
IDLE_NUDGES = 2  # turns that end with nothing running, nothing new and no ./robot done before the run ends


def _trim(text, n: int) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def codex_cmd(model: str, effort: str, thread: str | None, prompt: str) -> list[str]:
    cmd = ["codex", "exec"] + (["resume", thread] if thread else []) + ["--json", "--skip-git-repo-check", "-m", model,
                                                                      "-c", f"model_reasoning_effort={effort}",
                                                                      "-c", 'model_reasoning_summary="detailed"',
                                                                      "-c", "hide_agent_reasoning=false",
                                                                      # never ask: exec can't take an answer, and rejects
                                                                      # every approval request (run 1209-115114 warned)
                                                                      "-c", 'approval_policy="never"']  # fmt: skip
    cmd += ["-c", 'sandbox_mode="workspace-write"'] if thread else ["-s", "workspace-write"]
    return cmd + ["--", prompt]


class Driver:
    def __init__(self, run_dir: Path, jobs: Jobs, model: str, effort: str, deadline: float, max_turns: int, log,
                 thread: str | None = None, turns: int = 0):  # fmt: skip
        self.run_dir, self.jobs, self.model, self.effort = run_dir, jobs, model, effort
        self.ws = run_dir / "workspace"
        self.deadline, self.max_turns, self.log = deadline, max_turns, log
        self.thread: str | None = thread
        self.proc: subprocess.Popen | None = None
        self.turns = turns
        jobs.deadline = deadline

    def save(self) -> None:
        """What run --resume needs: the Codex thread, the turns so far, the time left."""
        (self.run_dir / "state.json").write_text(json.dumps({"thread": self.thread, "turns": self.turns, "model": self.model,
                                                             "effort": self.effort, "seconds_left": max(0.0, self.deadline - time.time()),
                                                             "started": self.jobs.t0, "robot_url": self.jobs.url,
                                                             "saved": time.time()}, indent=1))  # fmt: skip

    def while_paused(self) -> None:
        """Hold here while the person has the run paused; the pause doesn't count against the time."""
        if self.jobs.paused is None:
            return
        t0 = time.time()
        self.log("paused: no new turn until the person resumes (python -m chefbot.realagent resume RUN_DIR)")
        while self.jobs.paused is not None:
            time.sleep(0.3)
        self.deadline += time.time() - t0
        self.jobs.deadline = self.deadline
        self.save()

    def turn(self, prompt: str) -> None:
        self.turns += 1
        self.log(f"--- turn {self.turns} ({'resume' if self.thread else 'new'})")
        if prompt != FIRST:
            self.log("[to the agent] " + _trim(prompt, 600))
        prompt = f"{self.jobs.clock()}\n\n{prompt}"
        entry = getattr(self.log, "entry", None)
        if entry:
            entry(f"turn {self.turns}: the prompt", prompt)
        self.proc = subprocess.Popen(codex_cmd(self.model, self.effort, self.thread, prompt), cwd=self.ws,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)  # fmt: skip
        for line in self.proc.stdout:
            if hasattr(self.log, "event"):
                self.log.event(self.turns, line)
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                self.log(f"[codex] {line.rstrip()[:300]}")
                continue
            if ev.get("type") == "thread.started" and not self.thread:
                self.thread = ev.get("thread_id")
                (self.run_dir / "codex_thread").write_text(f"{self.thread}\n")
            item = ev.get("item") or {}
            if ev.get("type") == "item.started" and item.get("type") == "command_execution":
                self.log(f"$ {_trim(item.get('command'), 300)}")
            if ev.get("type") == "item.completed":
                kind = item.get("type")
                if kind == "agent_message":
                    self.log(f"[agent says] {_trim(item.get('text'), 1500)}")
                    entry and entry("the agent says", item.get("text", ""))
                elif kind == "reasoning":
                    self.log(f"[thinks] {_trim(item.get('text'), 800)}")
                    entry and entry("the agent thinks", item.get("text", ""))
                elif kind == "command_execution":
                    out = item.get("aggregated_output") or ""
                    self.log(f"  -> exit {item.get('exit_code')}" + (f" | {_trim(out[-400:], 400)}" if out.strip() else ""))
                    entry and entry(f"command (exit {item.get('exit_code')})",
                                    f"$ {item.get('command')}\n{item.get('aggregated_output', '')}")
                elif entry:
                    entry(f"item: {kind}", json.dumps(item, indent=1, default=str))
            elif ev.get("type") in ("turn.failed", "error"):
                self.log(f"[codex] {json.dumps(ev)[:400]}")
        self.proc.wait()
        self.proc = None
        self.save()

    def run(self, prompt: str = FIRST) -> str:
        idle = 0
        while True:
            self.while_paused()
            if late := self.jobs.take_notices():  # e.g. the resume notice, after a pause before this turn
                prompt += "\n\nAlso new:\n\n" + "\n\n".join(late)
            self.turn(prompt)
            if self.jobs.done is not None:
                return f"done: {self.jobs.done}"
            if time.time() > self.deadline or self.turns >= self.max_turns:
                return "out of time" if time.time() > self.deadline else "out of turns"
            self.while_paused()
            notices = self.jobs.take_notices()
            if not notices and self.jobs.current is None and not self.jobs.timers:
                idle += 1
                if idle > IDLE_NUDGES:
                    return "the agent stopped without ./robot done"
                prompt = "Your turn ended; nothing is running and nothing new came in. Carry on toward the goal, or ./robot done \"...\" if it is done or can't be."
                continue
            while not notices:  # a job is running or a timer is set: wait for what comes next (or the person)
                self.while_paused()
                self.jobs.wake.wait(5.0)
                notices = self.jobs.take_notices()
                if self.jobs.done is not None or time.time() > self.deadline:
                    break
            if not notices:
                continue
            idle = 0
            prompt = "New since your last turn:\n\n" + "\n\n".join(notices)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def _env() -> dict:
    from chefbot.runtime import models as M

    M.load_env(REPO / ".env")
    return dict(os.environ)


def start(a, with_codex: bool) -> int:
    if getattr(a, "resume", None):
        return restart(a)
    goal = a.goal or (Path(a.goal_file).read_text() if a.goal_file else None)
    if a.task:
        f = TASKS / f"{a.task}.md"
        if not f.exists():
            raise SystemExit(f"no task {a.task!r}; tasks: {', '.join(sorted(p.stem for p in TASKS.glob('*.md')))}")
        goal = f.read_text()
    if not goal:
        raise SystemExit("--task, --goal or --goal-file")
    run_dir = Path(a.dir) if a.dir else RUNS / time.strftime("%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir)
    log.entry("the goal", goal)

    ws = W.make(run_dir / "workspace", goal, Path(a.plan) if a.plan else None)
    jobs = Jobs(ws, env=_env(), log=log, url=getattr(a, "robot_url", None))
    log(f"the robot: {jobs.url or 'environments/real/config.yaml url'}")
    server = Server(run_dir, ws, jobs, log=log).start()
    driver = None
    if with_codex:
        driver = Driver(run_dir, jobs, a.model, a.effort, time.time() + a.hours * 3600, a.max_turns, log)
    return _serve(run_dir, jobs, server, log, driver)


def restart(a) -> int:
    """run --resume RUN_DIR: the harness again on a run whose harness ended, the same Codex thread and workspace."""
    run_dir = Path(a.resume)
    ws = run_dir / "workspace"
    if not ws.exists():
        raise SystemExit(f"no run at {run_dir}")
    state, before = {}, {}
    for name, d in (("state.json", state), ("result.json", before)):
        try:
            d.update(json.loads((run_dir / name).read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    thread = state.get("thread") or ((run_dir / "codex_thread").read_text().strip() if (run_dir / "codex_thread").exists() else None)
    log = RunLog(run_dir)
    W.refresh_cli(ws)
    jobs = Jobs(ws, env=_env(), log=log, url=getattr(a, "robot_url", None) or state.get("robot_url"))
    log(f"the robot: {jobs.url or 'environments/real/config.yaml url'}")
    jobs.t0 = state.get("started", jobs.t0)
    found = jobs.restore()
    server = Server(run_dir, ws, jobs, log=log).start()
    hours = a.hours if a.hours_given else state.get("seconds_left", a.hours * 3600) / 3600
    model = a.model if a.model_given else state.get("model", a.model)
    effort = a.effort if a.effort_given else state.get("effort", a.effort)
    log.entry("the harness restarted", f"thread {thread}; turns so far {state.get('turns', 0)}; {hours:.2f} h left; "
                                       f"it had ended: {before.get('end', '(no result: it died)')}\n" + "\n".join(found))  # fmt: skip
    driver = Driver(run_dir, jobs, model, effort, time.time() + hours * 3600, a.max_turns + state.get("turns", 0), log,
                    thread=thread, turns=state.get("turns", 0))  # fmt: skip
    prompt = FIRST
    if thread:
        prompt = ("New since your last turn:\n\n[the harness restarted] The harness running you stopped "
                  f"({before.get('end', 'it died')}) and has been restarted; this is the same run and your workspace, "
                  "notes.md and jobs/ are as you left them. Your last turn may have been cut off partway. "
                  + (" ".join(found) + " " if found else "")
                  + "The person may have moved the robot or things in the kitchen meanwhile, and any burner left on kept "
                  "heating: ./robot status and ./robot look before you act, then carry on toward the goal.")  # fmt: skip
    return _serve(run_dir, jobs, server, log, driver, prompt)


def _serve(run_dir: Path, jobs: Jobs, server: Server, log, driver, prompt: str = FIRST) -> int:
    ws = run_dir / "workspace"
    log(f"run {run_dir}\n  the person's channel: python -m chefbot.realagent talk {run_dir} \"...\"\n"
        f"  pause: python -m chefbot.realagent pause {run_dir} \"why\"   resume: python -m chefbot.realagent resume {run_dir} \"...\"")  # fmt: skip
    end = "stopped"
    try:
        if driver is not None:
            end = driver.run(prompt)
        else:
            log(f"serving: cd {ws} && ./robot --help   (Ctrl-C ends)")
            while jobs.done is None:
                time.sleep(0.5)
            end = f"done: {jobs.done}"
    except KeyboardInterrupt:
        end = "stopped by Ctrl-C"
    finally:
        if driver is not None:
            driver.stop()
            driver.save()
        log(f"end: {end}; {jobs.stop()}")
        jobs.close()
        server.close()
        log.entry("the run ended", end)
        if not end.startswith("done"):
            log(f"carry on with: python -m chefbot.realagent run --resume {run_dir}")
        (run_dir / "result.json").write_text(json.dumps({"end": end, "jobs": [j.brief() for j in jobs.jobs],
                                                         "turns": getattr(driver, "turns", 0)}, indent=1, default=str))  # fmt: skip
        log.close()
    return 0


def in_tmux(a) -> int:
    """run, in a tmux window: the harness above (the live view), the chat pane below."""
    run_dir = Path(a.resume or a.dir or RUNS / time.strftime("%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    inner = [sys.executable, "-m", "chefbot.realagent", *sys.argv[1:], "--plain"]
    if not a.resume and not a.dir:
        inner += ["--dir", str(run_dir)]
    top = (f"{shlex.join(inner)}; echo; echo '--- the harness ended. Carry on with: python -m chefbot.realagent run "
           f"--resume {run_dir}  (Enter closes this pane)'; read")  # fmt: skip
    bottom = shlex.join([sys.executable, "-m", "chefbot.realagent", "chat", str(run_dir)])
    name = f"chefbot-{run_dir.name}".replace(".", "_").replace(":", "_")
    tm = ["tmux"]
    subprocess.run(tm + ["kill-session", "-t", name], capture_output=True)
    subprocess.run(tm + ["new-session", "-d", "-s", name, "-c", str(REPO), "-x", "220", "-y", "60", "bash", "-c", top], check=True)
    subprocess.run(tm + ["split-window", "-v", "-l", "30%", "-t", name, "-c", str(REPO), "bash", "-c", bottom], check=True)
    subprocess.run(tm + ["set-option", "-t", name, "mouse", "on"], capture_output=True)
    subprocess.run(tm + ["set-option", "-t", name, "history-limit", "100000"], capture_output=True)
    print(f"run {run_dir}\n  tmux session {name}: above the agent, below the chat (type to it; /pause /resume /stop)\n"
          f"  detach: Ctrl-b d; back: tmux attach -t {name}")  # fmt: skip
    if os.environ.get("TMUX"):
        return subprocess.run(tm + ["switch-client", "-t", name]).returncode
    os.execvp("tmux", tm + ["attach", "-t", name])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--task", help="a task of chefbot/realagent/tasks/ by name (e.g. shrimp_pasta)")
        p.add_argument("--goal", help="the task in words, instead of --task")
        p.add_argument("--goal-file")
        p.add_argument("--plan", help="the recipe plan (a .md), copied into the workspace's docs/")
        p.add_argument("--dir", help="the run's folder (default runs/realagent/<time>)")
        if name == "run":
            p.add_argument("--model")
            p.add_argument("--effort")
            p.add_argument("--hours", type=float)
            p.add_argument("--max-turns", type=int, default=200)
            p.add_argument("--resume", metavar="RUN_DIR", help="restart this run (its harness ended): the same thread and workspace")
            p.add_argument("--plain", action="store_true", help="no tmux window: the harness in this terminal only")
        p.add_argument("--robot-url", default=os.environ.get("CHEFBOT_ROBOT_URL"),
                       help="the onboard server for every job, e.g. ws://127.0.0.1:18765 (the cable's tunnel); default "
                            "$CHEFBOT_ROBOT_URL, else environments/real/config.yaml's")  # fmt: skip
    c = sub.add_parser("chat", help="the person's chat pane (run opens it): the conversation, /pause, /resume, /stop")
    c.add_argument("run_dir")
    t = sub.add_parser("talk", help="the person at the robot: a message to the agent")
    t.add_argument("run_dir")
    t.add_argument("text", nargs="+")
    pa = sub.add_parser("pause", help="the person: stop the running job and hold the agent until resume")
    pa.add_argument("run_dir")
    pa.add_argument("note", nargs="*")
    pa.add_argument("--keep-job", action="store_true", help="let the running job carry on")
    re_ = sub.add_parser("resume", help="the person: carry on after a pause (the agent is told what you say)")
    re_.add_argument("run_dir")
    re_.add_argument("note", nargs="*")
    a = ap.parse_args()
    if a.cmd == "pause":
        send_pause(Path(a.run_dir), " ".join(a.note), keep_job=a.keep_job)
        print("paused: the running job stops, the agent's robot commands are refused; resume with "
              f"python -m chefbot.realagent resume {a.run_dir} \"what you did\"")
        return 0
    if a.cmd == "chat":
        from chefbot.realagent.chat import chat

        return chat(Path(a.run_dir))
    if a.cmd == "run" and not a.plain and sys.stdin.isatty() and shutil.which("tmux"):
        return in_tmux(a)
    if a.cmd == "resume":
        send_resume(Path(a.run_dir), " ".join(a.note))
        print("resumed")
        return 0
    if a.cmd == "run":
        for k, default in (("model", "gpt-6-astra"), ("effort", "medium"), ("hours", 2.0)):
            setattr(a, f"{k}_given", getattr(a, k) is not None)
            if getattr(a, k) is None:
                setattr(a, k, default)
    if a.cmd == "talk":
        send_message(Path(a.run_dir), " ".join(a.text))
        chat = Path(a.run_dir) / "talk" / "chat.log"
        print(f"sent; the agent's replies appear in the run's console and {chat}")
        return 0
    return start(a, with_codex=a.cmd == "run")


if __name__ == "__main__":
    sys.exit(main())
