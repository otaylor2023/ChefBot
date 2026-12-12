"""The robot's jobs for the real agent: one at a time, each a run_real subprocess (runtime/run_real.py: the sandboxed
episode, the robot layer's guards, the map's guard on the base, the skill manifest's start place and speed, a skill's
review requests), its files in the agent's workspace (jobs/NN_<what>/).

Kinds: skill (a registered skill), program (the agent's own chefbot-v1 program, wrapped as an unregistered skill),
go (the base to a map place, the arm tucked), ready (the arm tucked), look (the cameras' frames, nothing moves). stop
interrupts the running job (Ctrl-C to run_real: the episode ends and saves, the robot holds where it is).

Notices (what the agent hears next, at the top of every ./robot output, and what wakes it between turns): a job ended
(what it returned), a skill asks for a review (its question, the allowed answers, its camera frames), a message from
the person at the robot.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SKILLS = REPO / "chefbot" / "skills"
MAP = "maps/src_kitchen_work"
LOOK_PROGRAM = Path(__file__).resolve().parent / "programs" / "look" / "realagent"
KIT = SKILLS / "_cooking" / "cookkit.py"
PROGRAM_MODELS = {"gemini-robotics-er-2-preview": {"runs": "api", "provider": "google", "key": "GEMINI_API_KEY"}}
VISION_MODELS = {"grounding-dino": {"runs": "vision_models"}, "sam2": {"runs": "vision_models"}}
REVIEW_ACTIONS = ("approve", "retry", "reposition", "return")


JOB_GAP_S = 3.0  # between one job's end and the next's start (run 1209-122220: 1 s after one ended, the next was
                 # refused, "another client is connected")
PROGRAM_STEPS = 9000  # a program's world-time budget, 10 min at 15 Hz (the default 90 s ran out while a review waited)
DEFAULT_SPEED = "normal"  # a job's speed when neither the agent (--speed) nor the skill's manifest (real.speed) sets one


class Busy(RuntimeError):
    pass


@dataclass
class Job:
    n: int
    kind: str
    what: str  # the skill, the program's name, the place
    args: dict
    out: Path
    cmd: list[str]
    started: float = field(default_factory=time.time)
    proc: subprocess.Popen | None = None
    ended: float | None = None
    end: str | None = None  # "returned", "stopped", "failed"
    returned: object = None
    reason: str | None = None
    handoff: dict | None = None
    reviews_seen: set = field(default_factory=set)

    def brief(self) -> dict:
        d = {"job": self.n, "kind": self.kind, "what": self.what, "args": self.args, "folder": str(self.out),
             "state": "running" if self.ended is None else self.end, "seconds": round((self.ended or time.time()) - self.started, 1)}
        if self.ended is not None:
            d["returned"], d["reason"] = self.returned, self.reason
            if self.handoff:
                d["handoff"] = self.handoff
        return d


class Jobs:
    """`runner`: the command prefix that runs an episode (default: this Python's run_real; tests put a fake there)."""

    def __init__(self, workspace: Path, runner: list[str] | None = None, env: dict | None = None, map_dir: str = MAP,
                 log=print, skills_root: Path = SKILLS, url: str | None = None):  # fmt: skip
        self.ws = Path(workspace)
        self.jobs_dir = self.ws / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.runner = runner or [sys.executable, "-u", "-m", "chefbot.runtime.run_real"]
        self.env = env
        self.map = map_dir
        self.skills_root = Path(skills_root)
        self.url = url  # the onboard server for every job (None: environments/real/config.yaml's)
        self.log = log
        self.jobs: list[Job] = []
        self.notices: list[str] = []
        self.wake = threading.Event()  # set when a notice arrives
        self.lock = threading.RLock()
        self.messages: list[dict] = []  # the person's (and the agent's replies)
        self.done: str | None = None  # the agent's ./robot done summary
        self.paused: dict | None = None  # {"t", "note"} while the person has the run paused (server.py)
        self.t0 = time.time()  # the run's start (a restarted run: its first start)
        self.deadline: float | None = None  # the run's end by its time budget (the driver keeps it)
        self._timers_file = self.ws / ".robot" / "timers.json"
        self.timers: dict[str, dict] = {}  # name -> {"due", "set", "minutes", "note"}: the agent's kitchen timers
        try:
            self.timers = json.loads(self._timers_file.read_text())
        except (OSError, json.JSONDecodeError):
            pass
        self._watch = threading.Thread(target=self._watch_loop, daemon=True)
        self._stop = threading.Event()
        self._watch.start()

    # -- notices -----------------------------------------------------------------------------------------------------

    def notify(self, text: str) -> None:
        with self.lock:
            self.notices.append(text)
        self.wake.set()

    def take_notices(self) -> list[str]:
        with self.lock:
            out, self.notices = self.notices, []
            self.wake.clear()
            return out

    # -- time: the clock and the agent's timers ------------------------------------------------------------------

    def set_timer(self, name: str, minutes: float, note: str = "") -> str:
        name = "".join(c for c in str(name) if c.isalnum() or c in "-_")[:30]
        if not name or not 0 < float(minutes) <= 600:
            raise ValueError("./robot timer NAME MINUTES [\"note\"]: a name, and 0 < minutes <= 600")
        now = time.time()
        with self.lock:
            self.timers[name] = {"due": now + float(minutes) * 60, "set": now, "minutes": float(minutes), "note": note}
            self._save_timers()
        self.log(f"[timer {name}] set: {float(minutes):g} min{' (' + note + ')' if note else ''}")
        return f"timer {name}: {float(minutes):g} min, up at {time.strftime('%H:%M:%S', time.localtime(now + float(minutes) * 60))}"

    def cancel_timer(self, name: str) -> str:
        with self.lock:
            if self.timers.pop(name, None) is None:
                raise ValueError(f"no timer {name!r} ({', '.join(self.timers) or 'none set'})")
            self._save_timers()
        return f"timer {name} cancelled"

    def _save_timers(self) -> None:
        self._timers_file.parent.mkdir(parents=True, exist_ok=True)
        self._timers_file.write_text(json.dumps(self.timers))

    def _fire_timers(self) -> None:
        now = time.time()
        with self.lock:
            due = [(k, t) for k, t in self.timers.items() if t["due"] <= now]
            for k, _ in due:
                del self.timers[k]
            if due:
                self._save_timers()
        for k, t in due:
            late = now - t["due"]
            self.notify(f"[timer {k}] is up: {t['minutes']:g} min, set at {time.strftime('%H:%M:%S', time.localtime(t['set']))}"
                        f"{' (' + t['note'] + ')' if t['note'] else ''}" + (f"; {late / 60:.0f} min ago" if late > 90 else ""))  # fmt: skip
            self.log(f"[timer {k}] up")

    def clock(self) -> str:
        """One line: the time, the run's time used and left, the timers, the running job."""
        now = time.time()
        parts = [time.strftime("%H:%M:%S"), f"run {_hm(now - self.t0)}"]
        if self.deadline is not None:
            parts.append(f"{_hm(self.deadline - now)} left")
        with self.lock:
            timers = sorted(self.timers.items(), key=lambda kv: kv[1]["due"])
        parts.append("timers: " + (", ".join(f"{k} {_ms(t['due'] - now)}" for k, t in timers) if timers else "none"))
        cur = self.current
        if cur is not None:
            parts.append(f"job {cur.n} ({cur.kind} {cur.what}) running {_ms(now - cur.started)}")
        if self.paused is not None:
            parts.append("PAUSED by the person")
        return "[" + " · ".join(parts) + "]"

    def wait_notice(self, timeout_s: float) -> dict:
        """Nothing running: until the next notice (a timer, the person) or timeout_s."""
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            with self.lock:
                if self.notices:
                    return {"state": "something new (above)"}
            self.wake.wait(min(1.0, max(0.0, t_end - time.time())))
        return {"state": f"nothing new in {timeout_s:.0f} s"}

    # -- starting jobs -----------------------------------------------------------------------------------------------

    @property
    def current(self) -> Job | None:
        with self.lock:
            return next((j for j in reversed(self.jobs) if j.ended is None), None)

    def _new(self, kind: str, what: str, args: dict, cmd_tail: list[str]) -> Job:
        with self.lock:
            cur = self.current
            if cur is not None:
                raise Busy(f"job {cur.n} ({cur.kind} {cur.what}) is running: ./robot wait {cur.n}, or ./robot stop")
            last = max((j.ended for j in self.jobs if j.ended is not None), default=0.0)
            if time.time() - last < JOB_GAP_S:  # the server lets the last job's connection go first
                time.sleep(JOB_GAP_S - (time.time() - last))
            n = max((j.n for j in self.jobs), default=0) + 1
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in what)[:40]
            out = self.jobs_dir / f"{n:02d}_{kind}_{safe}"
            cmd = [*self.runner, *cmd_tail, *(["--url", self.url] if self.url else []), "--out", str(out)]
            job = Job(n, kind, what, args, out, cmd)
            self.jobs.append(job)
            out.mkdir(parents=True, exist_ok=True)
            (out / "command.txt").write_text(" ".join(cmd) + "\n")
            job.proc = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=open(out / "console.txt", "w"),
                                        stderr=subprocess.STDOUT, env=self.env, start_new_session=True)  # fmt: skip
            (out / "job.json").write_text(json.dumps({"n": n, "kind": kind, "what": what, "args": args,
                                                      "started": job.started, "pid": job.proc.pid}, default=str))  # fmt: skip
            self.log(f"[job {n}] {kind} {what} {json.dumps(args) if args else ''}")
            return job

    @staticmethod
    def _arg_flags(args: dict) -> list[str]:
        flags = []
        for k, v in (args or {}).items():
            if not str(k).isidentifier():
                raise ValueError(f"bad argument name {k!r}")
            flags += ["--arg", f"{k}={json.dumps(v) if not isinstance(v, str) else v}"]
        return flags

    def skill(self, name: str, args: dict | None = None, start_at: str | None = None, no_start_at: bool = False,
              speed: str | None = None, ready: bool = False, keep_arm: bool = False) -> Job:  # fmt: skip
        if name.startswith(("_", "/")) or ".." in name or not (self.skills_root / name / "skill.yaml").exists():
            raise ValueError(f"no skill {name!r} (./robot skills lists them)")
        tail = ["--skill", name, "--map", self.map, *self._arg_flags(args or {})]
        tail += ["--start-at", start_at] if start_at else []
        tail += ["--no-start-at"] if no_start_at else []
        if not speed:  # the skill's own real.speed, else the agent's default
            try:
                speed = None if ((yaml.safe_load((self.skills_root / name / "skill.yaml").read_text()) or {}).get("real") or {}).get("speed") else DEFAULT_SPEED
            except (OSError, yaml.YAMLError, AttributeError):
                speed = DEFAULT_SPEED
        tail += ["--speed", speed] if speed else []
        tail += ["--ready"] if ready else []
        tail += ["--keep-arm"] if keep_arm else []
        return self._new("skill", name, args or {}, tail)

    def program(self, path: Path, args: dict | None = None, arm_only: bool = False, speed: str | None = None,
                vision: bool | None = None) -> Job:  # fmt: skip
        """The agent's own program (a .py with run(robot, **args) on the chefbot-v1 API), as an unregistered skill:
        its folder holds it as main.py, the cooking kit beside it (import cookkit), and a manifest."""
        path = (self.ws / path).resolve() if not Path(path).is_absolute() else Path(path)
        if not path.is_file() or path.suffix != ".py":
            raise ValueError(f"no program {path} (a .py file with run(robot, ...))")
        with self.lock:
            n = max((j.n for j in self.jobs), default=0) + 1
        version = f"p{n:02d}_" + "".join(c if c.isalnum() or c == "_" else "_" for c in path.stem)
        d = self.ws / ".programs" / "program" / version  # the skill loader's <name>/<version>
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        shutil.copy(path, d / "main.py")
        if KIT.exists():
            shutil.copy(KIT, d / "cookkit.py")
        for extra in path.parent.glob("*.py"):  # its helper modules beside it
            if extra != path and not (d / extra.name).exists():
                shutil.copy(extra, d / extra.name)
        if vision is None:
            vision = bool(os.environ.get("VISION_URL") or (self.env or {}).get("VISION_URL"))
        manifest = {"name": "program", "version": version, "entry": "main.py:run", "interface": "chefbot-v1",
                    "envs": ["real"], "sandboxed": True, "robot": "tidybot_fr3", "arm_only": bool(arm_only),
                    "cameras": ["wrist", "pole"], "speed": speed or DEFAULT_SPEED,
                    "description": f"the real agent's program {path.name}",
                    "args": {k: {"type": _type(v)} for k, v in (args or {}).items()},
                    "models": {**PROGRAM_MODELS, **(VISION_MODELS if vision else {})}, "privileged": False,
                    "provenance": {"written": f"by the real agent ({path})"},
                    "real": {"control_steps": PROGRAM_STEPS}}  # fmt: skip
        (d / "skill.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        tail = ["--skill", str(d), "--map", self.map, "--no-start-at", *self._arg_flags(args or {})]
        tail += ["--speed", speed or DEFAULT_SPEED]
        return self._new("program", path.name, args or {}, tail)

    def go(self, place: str, keep_arm: bool = False) -> Job:
        """The base to a place, the arm tucked first (run_real's high ready, folded over the base) and left tucked there:
        the job at the place is the arm-holding look program, not ready/v1 (whose low ready, out in front, it used to end
        in: 2026-12-09). keep_arm: no tuck either, the arm keeps its pose and rides along."""
        tail = ["--skill", str(LOOK_PROGRAM), "--map", self.map, "--start-at", place, "--speed", DEFAULT_SPEED]
        return self._new("go", place, {"keep_arm": True} if keep_arm else {}, tail + (["--keep-arm"] if keep_arm else []))

    def ready(self) -> Job:
        """The arm to the high ready (run_real --ready: the host's READY, folded up over the base), then nothing."""
        return self._new("ready", "ready", {}, ["--skill", str(LOOK_PROGRAM), "--map", self.map, "--no-start-at", "--ready",
                                                "--speed", DEFAULT_SPEED])  # fmt: skip

    def look(self) -> Job:
        return self._new("look", "look", {}, ["--skill", str(LOOK_PROGRAM), "--no-start-at"])

    def restore(self) -> list[str]:
        """A restarted harness: the workspace's earlier jobs, as ended jobs (their numbers, folders, results), so
        numbering goes on and ./robot logs / point still reach them. A job the old harness left running (it died
        without stopping it) is stopped now. Returns what it found, for the agent."""
        said = []
        for d in sorted(self.jobs_dir.glob("[0-9][0-9]*_*")):
            if not d.is_dir():
                continue
            try:
                meta = json.loads((d / "job.json").read_text())
            except (OSError, json.JSONDecodeError):
                head, _, rest = d.name.partition("_")
                kind, _, what = rest.partition("_")
                meta = {"n": int(head) if head.isdigit() else 0, "kind": kind, "what": what, "args": {}, "started": d.stat().st_mtime}
            job = Job(int(meta["n"]), meta["kind"], meta["what"], meta.get("args") or {}, d, [], started=meta.get("started", 0.0))
            pid = meta.get("pid")
            if pid and _alive_run_real(pid):
                try:
                    os.killpg(pid, signal.SIGINT)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                said.append(f"job {job.n} ({job.kind} {job.what}) was still running from before the restart: stopped now "
                            f"(the robot holds where it is)")  # fmt: skip
            res = {}
            try:
                res = json.loads((d / "result.json").read_text())
            except (OSError, json.JSONDecodeError):
                pass
            job.returned, job.handoff = res.get("returned"), res.get("handoff")
            if res:
                job.end = "failed" if job.handoff or (isinstance(job.returned, dict) and job.returned.get("ok") is False) else "returned"
                job.reason = res.get("end")
            else:
                job.end, job.reason = "interrupted", "the harness stopped while it ran (no result)"
            job.ended = (d / "result.json").stat().st_mtime if res else time.time()
            self.jobs.append(job)
        self.jobs.sort(key=lambda j: j.n)
        return said

    def stop(self, reason: str = "stopped by the agent") -> str:
        cur = self.current
        if cur is None or cur.proc is None:
            return "nothing running: the robot holds where it is"
        if cur.proc.poll() is not None:
            return f"job {cur.n} had already ended"
        try:
            os.killpg(cur.proc.pid, signal.SIGINT)  # run_real: Ctrl-C, the episode saves, the robot holds
        except (ProcessLookupError, PermissionError):  # (macOS: a group whose leader just exited)
            try:
                cur.proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
        cur.reason = reason
        return f"job {cur.n} stopped (the robot holds where it is)"

    # -- reviews -----------------------------------------------------------------------------------------------------

    def open_reviews(self) -> list[dict]:
        out = []
        for job in self.jobs:
            if job.ended is not None:  # nobody is left to read the answer
                continue
            for req in sorted((job.out / "reviews").glob("*/request.json")):
                folder = req.parent
                if (folder / "closed").exists() or (folder / "reply.json").exists():
                    continue
                try:
                    r = json.loads(req.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                out.append({"review": r["request_id"][:8], "job": job.n, "question": r["question"], "actions": r["actions"],
                            "images": [str(folder / im) for im in r.get("images", [])], "folder": str(folder)})  # fmt: skip
        return out

    def answer(self, review: str, action: str, offset=None, *, camera=None, pixel=None) -> str:
        from chefbot.runtime.review import submit

        match = [r for r in self.open_reviews() if r["review"].startswith(review) or Path(r["folder"]).name.startswith(review)]
        if len(match) != 1:
            raise ValueError(f"no open review {review!r}" if not match else f"review {review!r} is ambiguous")
        r = match[0]
        if action not in r["actions"]:
            raise ValueError(f"this review takes {', '.join(r['actions'])}")
        submit(r["folder"], action, offset, camera=camera, pixel=pixel)
        return f"answered review {r['review']} (job {r['job']}): {action}"

    # -- watching ----------------------------------------------------------------------------------------------------

    def _watch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001  (a watcher must not die)
                self.log(f"[jobs] watch: {type(e).__name__}: {e}")
            time.sleep(0.3)

    def _tick(self) -> None:
        self._fire_timers()
        with self.lock:
            jobs = list(self.jobs)
        for job in jobs:
            if job.ended is None:
                for r in self.open_reviews():
                    if r["job"] == job.n and r["review"] not in job.reviews_seen:
                        job.reviews_seen.add(r["review"])
                        self.notify(f"[review {r['review']}] job {job.n} ({job.kind} {job.what}) asks: {r['question']}\n"
                                    f"  answers: {', '.join(r['actions'])} (./robot review {r['review']} ACTION)\n"
                                    f"  frames: {', '.join(r['images'])}")  # fmt: skip
                if job.proc is not None and job.proc.poll() is not None:
                    self._finish(job)

    def _finish(self, job: Job) -> None:
        res = {}
        try:
            res = json.loads((job.out / "result.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        job.returned = res.get("returned")
        job.handoff = res.get("handoff")
        stopped = str(job.reason or "").startswith("stopped") or res.get("end") == "stopped by Ctrl-C"
        if stopped:
            job.end = "stopped"
        elif job.handoff or isinstance(job.returned, dict) and (job.returned.get("ok") is False or job.returned.get("needs_review")):
            job.end = "failed"
            job.reason = (job.handoff or job.returned).get("reason", "skill needs agent input")
        elif job.proc.returncode == 0 and res:
            job.end = "returned"
            job.reason = res.get("end")
        else:
            job.end = "failed"
            job.reason = res.get("end") or _tail(job.out / "console.txt", 6)
        job.ended = time.time()
        said = json.dumps(job.returned, default=str)
        if len(said) > 1500:
            said = said[:1500] + "…"
        if job.handoff:
            said += "\n  Inspect the terminal handoff and choose the next action. Frames: " + ", ".join(job.handoff["images"])
        self.notify(f"[job {job.n} ended: {job.end} after {_ms(job.ended - job.started)}] {job.kind} {job.what}: {job.reason or ''} returned {said}\n"
                    f"  files: {job.out} (console.txt, skill_log.txt, images/)")  # fmt: skip
        self.log(f"[job {job.n}] {job.end}: {job.reason}")

    def wait(self, n: int | None = None, timeout_s: float = 600.0) -> dict:
        """Until job n (default: the running one) ends or a review opens for it."""
        job = self.get(n) if n is not None else self.current
        if job is None:
            return {"state": "nothing running"}
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            if job.ended is not None:
                break
            if any(r["job"] == job.n for r in self.open_reviews()):
                return {**job.brief(), "state": "waiting for a review"}
            time.sleep(0.3)
        return job.brief()

    def get(self, n: int) -> Job:
        for j in self.jobs:
            if j.n == int(n):
                return j
        raise ValueError(f"no job {n}")

    def close(self) -> None:
        self.stop()
        cur = self.current
        if cur is not None and cur.proc is not None:
            try:
                cur.proc.wait(20)
            except subprocess.TimeoutExpired:
                cur.proc.kill()
        self._stop.set()


def _hm(seconds: float) -> str:
    """Hours and minutes, spelled out ("1h58m"): "1:58" read as 1 min 58 s twice (runs 1209-131629, 1209-140614)."""
    m = max(0, int(seconds // 60))
    return f"{m // 60}h{m % 60:02d}m"


def _ms(seconds: float) -> str:
    """Minutes and seconds, spelled out ("4m12s")."""
    s = max(0, int(seconds))
    return f"{s // 60}m{s % 60:02d}s"


def _alive_run_real(pid: int) -> bool:
    """pid is a live run_real (not a reused pid)."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "run_real" in cmd or "fake_run_real" in cmd


def point_in(job_out: Path, camera: str, u: float, v: float, r: int = 6) -> dict:
    """The 3D point at pixel (u, v) of a job's saved camera frame (checkpoints/<camera>.npz: ./robot look's): the median
    of the valid depth within r pixels (widened to 25 px if there is none), in that job's odom and in the root frame
    (the arm's base on the robot: x forward, y left, z up; valid while the base hasn't moved since)."""
    import numpy as np

    f = Path(job_out) / "checkpoints" / f"{camera}.npz"
    if not f.exists():
        raise ValueError(f"no saved depth for the {camera} camera in {job_out} (./robot look saves it)")
    z = np.load(f)
    d, K, T, b = z["depth"], z["K"], z["cam_to_odom"], z["base_pose_odom"]
    h, w = d.shape
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f"pixel ({u}, {v}) is outside the {w}x{h} image")
    for rr in (int(r), 25):
        v0, v1, u0, u1 = max(0, int(v) - rr), min(h, int(v) + rr + 1), max(0, int(u) - rr), min(w, int(u) + rr + 1)
        sub = d[v0:v1, u0:u1]
        ok = (sub > 0.05) & (sub < 3.0)
        if ok.sum() >= 5:
            break
    else:
        return {"camera": camera, "pixel": [u, v], "found": False, "reason": "no depth there (dark, shiny, thin or see-through)"}
    vv, uu = np.mgrid[v0:v1, u0:u1]
    q = np.stack([(uu[ok] - K[0, 2]) * sub[ok] / K[0, 0], (vv[ok] - K[1, 2]) * sub[ok] / K[1, 1], sub[ok]], 1)
    p = np.median(q @ T[:3, :3].T + T[:3, 3], axis=0)
    c, s_ = np.cos(b[2]), np.sin(b[2])
    dx, dy = p[0] - b[0], p[1] - b[1]
    root = [c * dx + s_ * dy, -s_ * dx + c * dy, p[2]]
    return {"camera": camera, "pixel": [u, v], "found": True, "depth_m": round(float(np.median(sub[ok])), 4),
            "within_px": rr, "points_used": int(ok.sum()), "root_xyz_m": [round(float(x), 4) for x in root],
            "odom_xyz_m": [round(float(x), 4) for x in p], "spread_m": round(float(np.std(sub[ok])), 4)}


def _type(v) -> str:
    return {bool: "boolean", int: "integer", float: "number"}.get(type(v), "string")


def _tail(path: Path, n: int) -> str:
    try:
        return " | ".join(path.read_text().strip().splitlines()[-n:])[-600:]
    except OSError:
        return ""
