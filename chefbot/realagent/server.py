"""The harness's side of ./robot (robot_cli.py): answers the agent's requests from its workspace's .robot/ipc/, with the
jobs (jobs.py); and the person's channel (talk/ in the run's folder, outside the agent's workspace): a message the
person sends reaches the agent as a notice, and the agent can then answer it (./robot reply), only then.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import yaml

from chefbot.realagent.jobs import SKILLS, Busy, Jobs


# The skills the agent is given (and may run): the cooking ones. The rest of the registry (diagnostics, older fridge
# and pick-up versions, sim-lab skills) stays out of its list and is refused by ./robot skill.
AGENT_SKILLS = (
    "stove_controls/v1",
    "open_fridge/fr3_fridge1_v163_stock", "pick_up/fridge_bowl_v1", "close/fridge_right_v1",
    "pour/bowl_v1", "grasp_cup/v1", "pour/cup_v1", "set_down/v1", "pour/pasta_box_v1", "pour/can_v1",
    "stir/spoon_v1", "rack_spoon/v1",
    "sieve_dump/v1",
)  # fmt: skip


def skill_list() -> list[dict]:
    """The skills the agent can run: AGENT_SKILLS (each registered, chefbot-v1, for the real robot)."""
    out = []
    for f in sorted(SKILLS.glob("*/*/skill.yaml")):
        if f"{f.parts[-3]}/{f.parts[-2]}" not in AGENT_SKILLS:
            continue
        try:
            m = yaml.safe_load(f.read_text()) or {}
        except yaml.YAMLError:
            continue
        if "real" not in (m.get("envs") or []) or m.get("interface") != "chefbot-v1":
            continue
        desc = " ".join(str(m.get("description") or "").split())
        args = {k: (v.get("doc") if isinstance(v, dict) else v) for k, v in (m.get("args") or {}).items()}
        defaults = {k: v.get("default") for k, v in (m.get("args") or {}).items() if isinstance(v, dict) and "default" in v}
        real = m.get("real") or {}
        out.append({"skill": f"{f.parts[-3]}/{f.parts[-2]}", "description": desc, "args": args, "defaults": defaults,
                    "moves_base": not m.get("arm_only", False), "starts_at": real.get("start_at"),
                    "assumes": " ".join(str(m.get("assumes") or "").split()) or None})  # fmt: skip
    return out


# After every robot action the agent starts (2026-12-09: a run planned "pasta once the water boils", then poured it a
# minute after the heat went on).
PLAN_CUE = ("[plan] Check this against your plan in notes.md: is it the step the plan says comes now, with the timing "
            "it gives? If not, update the plan in notes.md first, then act on it.")

# Commands that move the robot or end the run: refused while the person has the run paused.
MOVING = {"skill", "run", "go", "ready", "look", "review", "done"}


class Server:
    def __init__(self, run_dir: Path, workspace: Path, jobs: Jobs, log=print):
        self.run_dir, self.ws, self.jobs, self.log = Path(run_dir), Path(workspace), jobs, log
        self.ipc = self.ws / ".robot" / "ipc"
        self.ipc.mkdir(parents=True, exist_ok=True)
        self.talk = self.run_dir / "talk"
        (self.talk / "inbox").mkdir(parents=True, exist_ok=True)
        self.chat = self.talk / "chat.log"
        if self.chat.exists() and " person: " in self.chat.read_text():  # a restarted run: the person had written
            jobs.messages.append({"from": "person", "text": "(before the restart)", "t": 0.0})
        self.control = self.run_dir / "control"  # pause.json / resume.json: the person's pause (outside the workspace)
        self.control.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "Server":
        self.thread.start()
        return self

    def close(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            for f in sorted(self.ipc.glob("req_*.json")):
                rid = f.stem[4:]
                try:
                    req = json.loads(f.read_text())
                    f.unlink()
                except (OSError, json.JSONDecodeError):
                    continue
                threading.Thread(target=self._answer, args=(rid, req), daemon=True).start()
            for f in sorted((self.talk / "inbox").glob("*.json")):
                try:
                    m = json.loads(f.read_text())
                    f.unlink()
                except (OSError, json.JSONDecodeError):
                    continue
                self._person_says(str(m.get("text", "")))
            self._pause_check()
            time.sleep(0.1)

    # -- pause -------------------------------------------------------------------------------------------------------

    def _pause_check(self) -> None:
        J, pause, resume = self.jobs, self.control / "pause.json", self.control / "resume.json"
        entry = getattr(self.log, "entry", None)
        stop = self.control / "stop.json"
        if stop.exists():  # the person stops the running job (the agent is told by the job's end notice)
            stop.unlink(missing_ok=True)
            said = J.stop(reason="stopped by the person at the robot")
            self.log(f"[the person stopped the job] {said}")
            entry and entry("the person stopped the running job", said)
        if resume.exists():
            try:
                note = str(json.loads(resume.read_text()).get("note") or "")
            except (OSError, json.JSONDecodeError):
                note = ""
            resume.unlink(missing_ok=True)
            pause.unlink(missing_ok=True)
            if J.paused is not None:
                p, J.paused = J.paused, None
                mins = (time.time() - p["t"]) / 60
                self.log(f"[resumed] after {mins:.1f} min{': ' + note if note else ''}")
                entry and entry("the person resumed the run", note)
                J.notify(f"[the run was paused and is resumed] The person at the robot paused the run at "
                         f"{time.strftime('%H:%M:%S', time.localtime(p['t']))}{' (' + p['note'] + ')' if p['note'] else ''} "
                         f"and resumed it now, {mins:.0f} min later{': ' + note if note else ''}. While it was paused they "
                         f"may have moved the arm, the base or things in the kitchen by hand: look before you act, and "
                         f"redo anything that was cut off. Any burner left on kept heating.")  # fmt: skip
        elif pause.exists() and J.paused is None:
            try:
                m = json.loads(pause.read_text())
            except (OSError, json.JSONDecodeError):
                m = {}
            J.paused = {"t": time.time(), "note": str(m.get("note") or "")}
            said = ""
            if J.current is not None and not m.get("keep_job"):
                said = J.stop(reason="stopped: the person paused the run")
            self.log(f"[paused]{' ' + J.paused['note'] if J.paused['note'] else ''}{'; ' + said if said else ''}")
            entry and entry("the person paused the run", f"{J.paused['note']}\n{said}".strip())

    def _answer(self, rid: str, req: dict) -> None:
        t0 = time.time()
        try:
            r = self.handle(req)
        except (Busy, ValueError) as e:
            r = {"error": str(e)}
        except Exception as e:  # noqa: BLE001
            r = {"error": f"{type(e).__name__}: {e}"}
        r["notices"] = self.jobs.take_notices()
        r["clock"] = self.jobs.clock()
        if hasattr(self.log, "call"):
            self.log.call(req, r, t0)
        tmp = self.ipc / f".resp_{rid}.json"
        tmp.write_text(json.dumps(r, default=str))
        tmp.rename(self.ipc / f"resp_{rid}.json")

    # -- the person --------------------------------------------------------------------------------------------------

    def _person_says(self, text: str) -> None:
        text = " ".join(text.split())[:2000]
        if not text:
            return
        self.jobs.messages.append({"from": "person", "text": text, "t": time.time()})
        self._chat("person", text)
        self.jobs.notify(f"[message from the person at the robot] {text}\n  (you can answer: ./robot reply \"...\")")

    def _chat(self, who: str, text: str) -> None:
        with open(self.chat, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {who}: {text}\n")
        self.log(f"[{who}] {text}")

    # -- requests ----------------------------------------------------------------------------------------------------

    def handle(self, req: dict) -> dict:
        cmd, pos, fl = req.get("cmd"), list(req.get("pos") or []), dict(req.get("flags") or {})
        J = self.jobs
        if J.paused is not None and cmd in MOVING:
            p = J.paused
            raise ValueError(f"the run is paused by the person at the robot (since {time.strftime('%H:%M:%S', time.localtime(p['t']))}"
                             f"{': ' + p['note'] if p['note'] else ''}): nothing moves until they resume it. End your turn; "
                             f"you'll be woken when it resumes.")  # fmt: skip

        def args_from(i: int) -> dict:
            if len(pos) <= i:
                return {}
            a = json.loads(pos[i])
            if not isinstance(a, dict):
                raise ValueError("arguments are one JSON object: '{\"name\": value}'")
            return a

        def started(job) -> dict:
            return {"text": f"job {job.n} started: {job.kind} {job.what} (files: {job.out}). "
                            f"It runs in the background; ./robot wait {job.n} blocks until it ends or asks.\n{PLAN_CUE}"}  # fmt: skip

        if cmd == "skills":
            return {"skills": skill_list()}
        if cmd == "places":
            from chefbot.environments.real.build_map import load_places

            return {"places": {k: {kk: v[kk] for kk in ("x", "y", "yaw_deg") if kk in v} | ({"note": " ".join(str(v["note"]).split())} if v.get("note") else {})
                               for k, v in load_places(J.map).items()}}  # fmt: skip
        if cmd == "skill":
            if not pos:
                raise ValueError("./robot skill NAME ['{...}']")
            if J.skills_root == SKILLS and pos[0].strip("/") not in AGENT_SKILLS:
                raise ValueError(f"no skill {pos[0]!r} (./robot skills lists them)")
            return started(J.skill(pos[0], args_from(1), start_at=fl.get("start_at"), no_start_at=bool(fl.get("no_start_at")),
                                   speed=fl.get("speed"), ready=bool(fl.get("ready")), keep_arm=bool(fl.get("keep_arm"))))  # fmt: skip
        if cmd == "run":
            if not pos:
                raise ValueError("./robot run PROGRAM.py ['{...}']")
            p = Path(pos[0]).resolve()
            if not p.is_relative_to(self.ws.resolve()):
                raise ValueError("the program must be in your workspace")
            return started(J.program(p, args_from(1), arm_only=bool(fl.get("arm_only")), speed=fl.get("speed")))
        if cmd == "go":
            if not pos:
                raise ValueError("./robot go PLACE (./robot places)")
            return started(J.go(pos[0], keep_arm=bool(fl.get("keep_arm"))))
        if cmd == "ready":
            return started(J.ready())
        if cmd == "look":
            job = J.look()
            J.wait(job.n, 60)
            imgs = sorted(str(p) for p in (job.out / "images").glob("*.png")) if (job.out / "images").exists() else []
            return {"text": f"job {job.n} look: {job.end or 'running'}" + ("\n" + "\n".join(imgs) if imgs else ""),
                    "returned": job.returned}
        if cmd in ("stop", "hold"):
            return {"text": J.stop()}
        if cmd == "status":
            cur = J.current
            return {"running": cur.brief() if cur else None, "last": [j.brief() for j in J.jobs[-5:] if j.ended is not None],
                    "open_reviews": J.open_reviews()}
        if cmd == "wait":
            n = int(pos[0]) if pos else None
            if n is None and J.current is None:  # nothing running: until a timer is up or the person writes
                return J.wait_notice(float(fl.get("timeout", 600)))
            return J.wait(n, float(fl.get("timeout", 600)))
        if cmd == "logs":
            if not pos:
                raise ValueError("./robot logs JOB [-n N]")
            job = J.get(int(pos[0]))
            n = int(fl.get("n", 40))
            parts = []
            for name in ("console.txt", "skill_log.txt"):
                f = job.out / name
                if f.exists():
                    lines = [ln for ln in f.read_text(errors="replace").splitlines() if not ln.startswith("[real] state")]
                    parts.append(f"--- {f}\n" + "\n".join(lines[-n:]))
            return {"text": "\n".join(parts) or "(no logs yet)"}
        if cmd == "point":
            if len(pos) < 4 or (len(pos) - 2) % 2:
                raise ValueError("./robot point JOB CAMERA U V [U V ...] [-r PIXELS]")
            from chefbot.realagent.jobs import point_in

            job = J.get(int(pos[0]))
            uv = [float(x) for x in pos[2:]]
            r = int(fl.get("r", 6))
            return {"points": [point_in(job.out, pos[1], uv[i], uv[i + 1], r) for i in range(0, len(uv), 2)]}
        if cmd == "review":
            if len(pos) < 2:
                raise ValueError("./robot review ID ACTION [--offset DX DY]")
            return {"text": J.answer(pos[0], pos[1], fl.get("offset"), camera=fl.get("camera"), pixel=fl.get("pixel"))}
        if cmd == "reply":
            if not any(m["from"] == "person" for m in J.messages):
                raise ValueError("unknown command reply")
            text = " ".join(" ".join(pos).split())[:2000]
            if not text:
                raise ValueError('./robot reply "..."')
            J.messages.append({"from": "agent", "text": text, "t": time.time()})
            self._chat("agent", text)
            return {"text": "sent"}
        if cmd == "done":
            J.done = " ".join(pos) or "(no summary)"
            J.wake.set()
            return {"text": "the run ends after this turn"}
        if cmd == "timer":
            if len(pos) < 2:
                raise ValueError('./robot timer NAME MINUTES ["note"]  |  ./robot timer NAME off')
            if pos[1] == "off":
                return {"text": J.cancel_timer(pos[0])}
            try:
                minutes = float(pos[1])
            except ValueError:
                raise ValueError('./robot timer NAME MINUTES ["note"]: MINUTES a number') from None
            return {"text": J.set_timer(pos[0], minutes, " ".join(pos[2:]))}
        if cmd == "timers":
            return {"text": J.clock()}
        if cmd == "notices":
            return {"text": ""}
        raise ValueError(f"unknown command {cmd} (./robot --help)")


def send_pause(run_dir: Path, note: str = "", keep_job: bool = False) -> None:
    """The person: pause the run (python -m chefbot.realagent pause RUN_DIR). The running job stops (unless
    keep_job), the robot holds, the agent's robot commands are refused, and no new turn starts until resume."""
    c = Path(run_dir) / "control"
    if not (Path(run_dir) / "workspace").exists():
        raise SystemExit(f"no run at {run_dir}")
    c.mkdir(exist_ok=True)
    (c / "resume.json").unlink(missing_ok=True)
    (c / "pause.json").write_text(json.dumps({"note": note, "keep_job": keep_job, "t": time.time()}))


def send_stop(run_dir: Path) -> None:
    """The person: stop the running job now (the robot holds); the agent carries on."""
    c = Path(run_dir) / "control"
    c.mkdir(exist_ok=True)
    (c / "stop.json").write_text(json.dumps({"t": time.time()}))


def send_resume(run_dir: Path, note: str = "") -> None:
    c = Path(run_dir) / "control"
    if not (c / "pause.json").exists():
        raise SystemExit("the run isn't paused")
    (c / "resume.json").write_text(json.dumps({"note": note, "t": time.time()}))


def send_message(run_dir: Path, text: str) -> None:
    """The person's side of the channel: python -m chefbot.realagent talk RUN_DIR "..." ."""
    inbox = Path(run_dir) / "talk" / "inbox"
    if not inbox.exists():
        raise SystemExit(f"no run at {run_dir}")
    name = f"{time.time():.3f}"
    tmp = inbox / f".{name}.tmp"
    tmp.write_text(json.dumps({"text": text}))
    tmp.rename(inbox / f"{name}.json")
