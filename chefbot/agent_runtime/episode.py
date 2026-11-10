"""One agent episode: a tree of sandboxed programs (programs.py) on one FR3, in a world that never pauses (world.py).

    result = run_agent(host, task, "agents/open_fridge", out, root=bundle_dir, args={...}, limits={...})

The root (an agent, or a skill) starts with the task's arguments; it may call the programs its manifest lists (each
takes the robot until it ends) and start monitors (they watch and send it events; they never move). Every program is
its own process and speaks one interface over JSON lines (interface/): chefbot-v1 (a skill: the robot's own API,
unchanged), agent-v1 (calls, monitors, events, ask) or tick-v1 (agent-v1 ticked at 15 Hz: actions, guards, scopes, a
behavior tree, a blackboard, async models, a supervisor). This side serves each program's requests on its own thread.

Control. One program holds the robot at a time: the root, until it calls something that moves; a callee until it
returns or is cancelled, and then its caller again. Anyone else's act is refused (monitors never act). A callee that
returns leaves the robot holding its last command; one that is cancelled or stopped leaves it held where it is now
(world.hold_here). Cancelling a call cancels what it called.

Time. The world's time is the robot's (15 Hz control steps; a simulator stepped against the wall clock, a real host
in real time): nothing waits for a program. Budgets: the episode's (LIMITS: wall_s, model_usd, astra_calls), each
program's own (its manifest's `budget`) inside its caller's. A program past its time is stopped and its caller told.

The robot's link. When the robot layer halts the robot (a SafetyStop, a base stop), the world goes on holding, acts
are refused ("robot halted: ..."), and the root and the program holding the robot get {"type": "robot_halted"}. When
the robot drops off (a real host's link, its drivers restarting), the same with "robot_offline", and the runtime waits
for it: when it answers again, control resumes where it is (odom unchanged) and they get {"type": "robot_online"}. The
episode goes on either way; the root decides.

Files in `out`: result.json, programs.jsonl (who started and ended when), calls.jsonl (every request), log_NN_<ref>.txt
(each program's prints and robot.log), images/, robot_log.jsonl (runlog.py: what the robot sensed and did, the
starter tool), trace.jsonl (a simulator's measurements every step: ground truth, the trainsim's own; none on a robot).
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import programs as P
from .runlog import RunLog
from .world import HZ, World

HERE = Path(__file__).resolve().parent
LIMITS = {"wall_s": 300.0, "model_usd": 0.50, "astra_calls": 40, "astra_in_flight": 3}
MAX_ROWS = 600  # 40 s per act call
MAX_PROCS = 24  # programs started in one episode (calls and monitors)
ACT_OPS = {"act": ("whole", 11), "act_arm": ("arm", 8), "act_joints": ("joints", 8), "act_base": ("base", 3)}
ARM_ONLY_OPS = ("act_arm", "act_joints")
TICK_OPS = ("tick", "action_start", "action_replace", "action_cancel", "action_status", "llm_start", "llm_poll")


def interface_files() -> dict[str, Path]:
    """The program-side files, by name: chefbot-v1's skill_api.py (the robot's API: this package's interface/ may hold
    its own, else ChefBot's), agent_api.py and tick_v1.py (this package's)."""
    own = HERE / "interface"
    if (own / "skill_api.py").exists():
        skill_api = own / "skill_api.py"
    else:
        from chefbot.runtime.episode import INTERFACES

        skill_api = Path(INTERFACES["chefbot-v1"])
    return {"skill_api.py": skill_api, "agent_api.py": own / "agent_api.py", "tick_v1.py": own / "tick_v1.py"}


ENTRY = {"chefbot-v1": "skill_api.py", "agent-v1": "agent_api.py", "tick-v1": "tick_v1.py"}


def _sandbox(program_dir: Path, xchg: Path, deny: list[str], api: Path, also_read: list[Path]) -> list[str]:
    """ChefBot's skill sandbox (chefbot/runtime/episode.py), the tick-v1 skills an agent loads readable too."""
    from chefbot.runtime.episode import _sandbox_prefix

    pre = _sandbox_prefix(program_dir, xchg, deny, api)
    if also_read and pre[:1] == ["sandbox-exec"]:
        rules = pre[2].split("\n")
        k = next(i for i, r in enumerate(rules) if r.startswith("(deny file-write*"))
        rules[k:k] = [f'(allow file-read* (subpath "{Path(a).resolve()}"))' for a in also_read]
        pre = [pre[0], pre[1], "\n".join(rules)]
    elif also_read and pre[:1] == ["bwrap"]:
        k = pre.index("--bind")
        for a in also_read:
            pre[k:k] = ["--ro-bind", str(Path(a).resolve()), str(Path(a).resolve())]
    return pre


def _call_or_error(fn, *args) -> dict:
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:500], "cost_usd": 0.0}


class Proc:
    """One running program."""

    def __init__(self, ep: "AgentEpisode", pid: int, program: P.Program, parent: "Proc | None", role: str, args: dict | None):
        self.ep, self.id, self.program, self.parent, self.role = ep, pid, program, parent, role  # role: root | call | monitor
        self.acc = program.access(ep.allow)
        self.events: collections.deque = collections.deque()
        self.cv = threading.Condition()
        self.ended, self.result = False, None
        self.children: list[Proc] = []
        self.spent_usd, self.n_observe, self.n_images = 0.0, 0, 0
        self.tick_actions: set[int] = set()
        b = program.budget
        self.deadline = min(ep.deadline, time.monotonic() + float(b["wall_s"])) if b.get("wall_s") else ep.deadline
        if parent is not None:
            self.deadline = min(self.deadline, parent.deadline)
        self.usd_cap = float(b.get("model_usd", float("inf")))
        self.t_start = ep.world.time_s
        self.xchg = Path(tempfile.mkdtemp(prefix="agent_xchg_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        os.chmod(self.xchg, 0o777)
        if args:
            (self.xchg / "args.json").write_text(json.dumps(args))
            os.chmod(self.xchg / "args.json", 0o644)
        api = ep.api_dir / ENTRY[program.interface]
        from chefbot.runtime.episode import protected_paths, skill_python

        deny = protected_paths() + ep.deny
        skills = program.tick_skills() if program.interface == "tick-v1" else {}
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.xchg), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
               "SKILL_DENY": os.pathsep.join(deny), "SKILL_ALLOW": os.pathsep.join(str(d) for d in skills.values()),
               "PROGRAM_ENTRY": program.entry, "TICK_SKILLS": json.dumps({k: str(v) for k, v in skills.items()})}  # fmt: skip
        cmd = _sandbox(program.dir, self.xchg, deny, api, list(skills.values())) + [skill_python(), "-I", str(api), str(program.dir), str(self.xchg)]
        self.log = open(ep.out / f"log_{pid:02d}_{program.ref.strip('/').replace('/', '_')[-60:]}.txt", "w")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env,
                                     cwd=str(self.xchg), bufsize=1)  # fmt: skip
        self.thread = threading.Thread(target=self._serve, name=f"proc-{pid}", daemon=True)
        self.thread.start()

    @property
    def stack(self) -> list[str]:
        out, p = [], self
        while p is not None:
            out.append(p.program.ref)
            p = p.parent
        return out

    def usd_left(self) -> float:
        left, p = self.ep.limits["model_usd"] - self.ep.clock["model_usd"], self
        while p is not None:
            left = min(left, p.usd_cap - p.spent_usd)
            p = p.parent
        return left

    def charge(self, usd: float) -> None:
        p = self
        while p is not None:
            p.spent_usd += usd
            p = p.parent
        self.ep.clock["model_usd"] += usd

    def push(self, event: dict) -> None:
        with self.cv:
            self.events.append({"t": round(self.ep.world.time_s, 2), **event})
            self.cv.notify_all()

    def _serve(self) -> None:
        for line in self.proc.stdout:
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                self.log.write(f"[runtime] not a request: {line[:200]}\n")
                continue
            t0 = time.time()
            try:
                resp = self.ep.handle(self, req)
            except Exception as e:  # noqa: BLE001
                resp = {"error": f"{type(e).__name__}: {e}"[:500]}
            self.ep.log_call(self, req, resp, time.time() - t0)
            if req.get("op") == "done":
                self.ep.ended(self, "returned" if not req.get("error") else "raised", req.get("returned"), req.get("error"))
                return
            try:
                self.proc.stdin.write(json.dumps(resp) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                break
        self.ep.ended(self, "exited", None, None)

    def kill(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass

    def close(self) -> None:
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()
        shutil.rmtree(self.xchg, ignore_errors=True)


class AgentEpisode:
    def __init__(self, world: World, out: Path, root: Path, ledger=None, vision=None, limits: dict | None = None,
                 allow: dict | None = None, tag: str = "", runlog: RunLog | None = None, deny: list[str] | None = None,
                 gemini=None):  # fmt: skip
        """allow: what the episode lets programs use at most ({"llm", "vision" (bool or names), "astra"}); a program
        gets what its manifest lists within it. ledger / vision: chefbot.runtime.models' Ledger and Vision (None: no
        Gemini / no vision server). gemini: how Gemini is called (models.py: a proxy's, instead of the ledger's)."""
        self.world, self.out, self.root, self.ledger, self.vision, self.tag = world, Path(out), Path(root).resolve(), ledger, vision, tag
        self.limits = {**LIMITS, **(limits or {})}
        self.allow = {"llm": ledger is not None or gemini is not None, "vision": vision is not None, "astra": False, **(allow or {})}
        from . import models as MM

        self.gemini = gemini or (MM.local(ledger) if ledger is not None else None)
        if self.gemini is None:
            self.allow["llm"] = False
        elif allow is None or "llm" not in allow:
            self.allow["llm"] = True
        if vision is None:
            self.allow["vision"] = False
        self.deny = list(deny or [])
        self.deadline = time.monotonic() + float(self.limits["wall_s"])
        self.lock = threading.RLock()
        self.procs: dict[int, Proc] = {}
        self.ids = itertools.count(1)
        self.controller: Proc | None = None
        self.root_proc: Proc | None = None
        self.done = threading.Event()
        self.clock = {"model_usd": 0.0, "n_llm": 0, "n_vision": 0, "n_astra": 0, "astra_s": 0.0, "offline_s": 0.0}
        self.tickets: dict[int, dict] = {}  # Astra calls
        self.astra_sessions: dict[str, str] = {}
        self.llm_tickets: dict[int, dict] = {}  # Gemini calls started with llm_start (tick-v1)
        self.llm_ids = itertools.count(1)
        self.tick_reports: dict[int, dict] = {}
        self.questions: dict[int, dict] = {}
        self.qids = itertools.count(1)
        self.links: list[dict] = []
        self.runlog = runlog
        self.calls_log = open(self.out / "calls.jsonl", "w")
        self.tree = open(self.out / "programs.jsonl", "w")
        self.api_dir = Path(tempfile.mkdtemp(prefix="agent_api_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        for name, src in interface_files().items():
            shutil.copy(src, self.api_dir / name)
            os.chmod(self.api_dir / name, 0o644)
        os.chmod(self.api_dir, 0o755)
        world.on_link = self.link_changed

    # -- programs -----------------------------------------------------------------------

    def start(self, name: str, parent: Proc | None, role: str, args: dict | None) -> Proc:
        if parent is not None:
            program = P.load(parent.program.resolve(name), self.root)
            P.check_call(parent.program, program, parent.stack)
        else:
            program = P.load(name, self.root)
        ref = program.ref
        if role == "call" and program.kind == "monitor":
            raise P.ProgramError(f"{ref} is a monitor: start it with robot.monitor")
        if role == "monitor" and program.kind != "monitor":
            raise P.ProgramError(f"{ref} is not a monitor (its kind is {program.kind})")
        if program.kind == "action" and program.interface == "tick-v1":
            raise P.ProgramError(f"{ref} is a stepping skill (tick-v1): a tick-v1 agent loads it with robot.skill(name)")
        with self.lock:
            if len(self.procs) >= MAX_PROCS:
                raise P.ProgramError(f"at most {MAX_PROCS} programs per episode")
            p = Proc(self, next(self.ids), program, parent, role, args)
            self.procs[p.id] = p
            if parent is not None:
                parent.children.append(p)
            if role in ("root", "call") and p.acc["moves"]:
                if role == "call":  # the callee has the robot now: its caller's actions stop and hold
                    self.world.cancel()
                    if self.world.actions.engaged:
                        self.world.hold_here()
                self.controller = p
        self._tree({"start": p.id, "ref": ref, "role": role, "parent": parent.id if parent else None, "args": args})
        return p

    def ended(self, p: Proc, end: str, returned, error) -> None:
        with self.lock:
            if p.ended:
                return
            p.ended = True
            p.result = {"ok": end == "returned" and not error, "end": end, "returned": returned, "error": error,
                        "world_s": round(self.world.time_s - p.t_start, 2)}  # fmt: skip
            for c in p.children:
                if not c.ended:
                    self.stop(c, f"its caller {p.program.ref} ended")
            if self.controller is p:
                if end == "stopped":
                    self.world.hold_here()  # cancelled or out of time: held where it is now
                else:
                    self.world.cancel()  # it returned: the robot holds its last command
                    if self.world.actions.engaged:
                        self.world.hold_here()
                q = p.parent
                while q is not None and q.ended:
                    q = q.parent
                self.controller = q
        if p.parent is not None:
            kind = "done" if p.role == "call" else "monitor_ended"
            p.parent.push({"type": kind, "from": p.program.ref, ("ticket" if p.role == "call" else "monitor"): p.id, **p.result})
        self._tree({"end": p.id, "ref": p.program.ref, **{k: v for k, v in p.result.items() if k != "returned"}})
        if p is self.root_proc:
            self.done.set()

    def stop(self, p: Proc, why: str) -> None:
        p.kill()
        self.ended(p, "stopped", None, why)

    def watchdog(self) -> None:
        while not self.done.wait(0.25):
            now = time.monotonic()
            for p in list(self.procs.values()):
                if not p.ended and now > p.deadline:
                    self.stop(p, "time budget" if now < self.deadline else "episode time limit")

    def link_changed(self, link: str, reason: str) -> None:
        """The world's robot halted, went offline or came back: the root and the holder are told."""
        self.links.append({"t": round(self.world.time_s, 2), "link": link, "reason": reason})
        ev = {"type": f"robot_{link}", "reason": reason, "from": "runtime"}
        told = set()
        for p in (self.root_proc, self.controller):
            if p is not None and not p.ended and p.id not in told:
                p.push(ev)
                told.add(p.id)
        if self.runlog:
            self.runlog.event(self.world.time_s, ev)

    def _tree(self, rec: dict) -> None:
        if self.tree.closed:
            return
        self.tree.write(json.dumps({"t": round(self.world.time_s, 2), **rec}, default=str) + "\n")
        self.tree.flush()

    # -- requests ---------------------------------------------------------------------------

    def log_call(self, p: Proc, req: dict, resp: dict, dt: float) -> None:
        if self.calls_log.closed:  # a program's last request, after the episode closed
            return
        self.calls_log.write(json.dumps({"t": round(self.world.time_s, 2), "proc": p.id, "ref": p.program.ref, "op": req.get("op"),
                                         "dt_s": round(dt, 3), "error": resp.get("error")}) + "\n")  # fmt: skip
        if self.runlog and req.get("op") not in ("tick", "proprio", "log", "events", "call_poll", "llm_poll", "astra_poll", "action_status"):
            self.runlog.request(self.world.time_s, p.program.ref, req, resp)

    def _holder_error(self, p: Proc) -> dict | None:
        if not p.acc["moves"]:
            return {"error": "a monitor watches: it may not move the robot"}
        if self.controller is not p:
            holder = self.controller.program.ref if self.controller else "no one"
            return {"error": f"{holder} holds the robot: your commands are refused until it returns (or you cancel it)"}
        if self.world.link != "online":
            return {"error": self.world.link_reason}
        return None

    def _proprio(self) -> dict:
        return self.world.proprio()

    def _tick_op(self, p: Proc, op: str, req: dict) -> dict:
        world, acts = self.world, self.world.actions
        if op == "tick":
            after = int(req.get("after", -1))
            if isinstance(req.get("report"), dict) and req["report"]:
                self.tick_reports[p.id] = req["report"]
            step = world.wait_step(after)
            mine = [acts.all[i].info() for i in sorted(p.tick_actions)]
            p.tick_actions = {a["id"] for a in mine if a["status"] == "running"}
            with p.cv:
                events = list(p.events)
                p.events.clear()
            try:
                proprio = self._proprio()
            except Exception as e:  # noqa: BLE001  (offline)
                proprio = {"error": str(e)[:200]}
            return {"step": step, "t": round(step / HZ, 4), "missed": max(0, step - after - 1) if after >= 0 else 0, "proprio": proprio,
                    "actions": mine, "events": events, "link": world.link}  # fmt: skip
        if op in ("llm_start", "llm_poll"):
            if op == "llm_start":
                if not p.acc["llm"]:
                    return {"error": "this program may not call Gemini (its manifest lists no api model, or the run allows none)"}
                imgs = [np.load(p.xchg / Path(n).name) for n in req.get("images") or []]
                self.clock["n_llm"] += 1
                n = next(self.llm_ids)
                args = (req["model"], str(req.get("prompt", "")), imgs, int(req.get("max_output_tokens") or 1024), req.get("thinking_budget"),
                        req.get("response_schema"), req.get("temperature"), p.usd_left(), self.tag)  # fmt: skip
                box: dict = {}
                th = threading.Thread(target=lambda: box.update(r=_call_or_error(self.gemini, *args)), daemon=True)
                th.start()
                self.llm_tickets[n] = {"thread": th, "box": box, "proc": p.id, "charged": False}
                return {"ticket": n}
            t = self.llm_tickets.get(int(req.get("ticket") or 0))
            if t is None or t["proc"] != p.id:
                return {"error": "unknown ticket"}
            if t["thread"].is_alive():
                return {"ready": False}
            r = t["box"]["r"]
            if not t["charged"]:
                t["charged"] = True
                p.charge(float(r.get("cost_usd") or 0.0))
            return {"ready": True, **r}
        if op == "action_status":
            return {"actions": [acts.all[int(i)].info() for i in req.get("ids") or [] if int(i) in acts.all and acts.all[int(i)].owner is p]}
        if op == "action_start":
            err = self._holder_error(p)
            if err:
                return err
            res = str(req.get("resource"))
            if p.acc["arm_only"] and res == "base":
                return {"error": "this program is arm only: no base actions"}
            with world.held():
                a = acts.start(res, req.get("target"), world.time_s, req.get("frame"), req.get("timeout_s"), owner=p)
            p.tick_actions.add(a.id)
            return {"action": a.info()}
        a = acts.all.get(int(req.get("id") or 0))
        if a is None or a.owner is not p:
            return {"error": "unknown action"}
        with world.held():
            if op == "action_replace":
                err = self._holder_error(p)
                if err:
                    return err
                acts.replace(a.id, req.get("target"), world.time_s, req.get("frame"))
            else:
                acts.cancel(a.id, world.time_s)
        return {"action": a.info()}

    def handle(self, p: Proc, req: dict) -> dict:
        op = req.get("op")
        acc = p.acc
        if op == "done":
            return {}
        if time.monotonic() > p.deadline and op not in ("log", "budget"):
            return {"episode_over": True, "reason": "time budget"}
        if op == "proprio":
            return {"proprio": self._proprio()}
        if op in TICK_OPS:
            if p.program.interface != "tick-v1":
                return {"error": f"{op} is in tick-v1 (this program's interface is {p.program.interface})"}
            return self._tick_op(p, op, req)
        if op == "observe":
            return self._observe(p, req)
        if op in ACT_OPS:
            if p.program.interface == "tick-v1":
                return {"error": f"{op} blocks: a tick-v1 program moves with actions (robot.base / robot.arm / robot.gripper)"}
            err = self._holder_error(p)
            if err:
                return err
            if acc["arm_only"] and op not in ARM_ONLY_OPS:
                return {"error": f"this program is arm only: {op} is not available (act_arm or act_joints; the base holds)"}
            mode, width = ACT_OPS[op]
            rows = np.asarray(req.get("rows") or [], dtype=float)
            if rows.ndim != 2 or rows.shape[1] != width or not len(rows) or len(rows) > MAX_ROWS or not np.isfinite(rows).all():
                return {"error": f"rows must be 1..{MAX_ROWS} finite {width}-D rows"}
            recs, error = self.world.act(rows.tolist(), mode, until=lambda: self.controller is not p or time.monotonic() > p.deadline)
            if error:
                return {"error": error}
            steps = [{k: r[k] for k in ("pos_error_m", "rot_error_rad", "base_error_m", "ik_ok")} for r in recs]
            return {"proprio": self._proprio(), "steps": steps, **({"interrupted": True} if len(recs) < len(rows) else {})}
        if op in ("gripper_move", "gripper_grasp"):
            err = self._holder_error(p)
            if err:
                return err
            keys = ("width", "speed") if op == "gripper_move" else ("speed", "force")
            vals = [req.get(k) for k in keys]
            if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals):
                return {"error": f"{op} needs finite numbers"}
            self.world.gripper(op, *(float(v) for v in vals))
            return {"proprio": self._proprio()}
        if op in ("llm", "detect", "segment", "astra_start", "astra_poll", "astra_wait", "models"):
            return self._models(p, op, req)
        if op == "budget":
            left = max(0.0, p.deadline - time.monotonic())
            return {"budget": {"time_s": round(left, 1), "control_steps": int(left * HZ), "think_s": round(left, 1),
                               "model_usd": round(p.usd_left(), 4), "astra_calls": self.limits["astra_calls"] - self.clock["n_astra"]}}  # fmt: skip
        if op == "log":
            p.log.write(f"[t {self.world.time_s:.2f}] {str(req.get('text'))[:2000]}\n")
            p.log.flush()
            return {}
        if op in ("save_image", "show"):
            p.n_images += 1
            if p.n_images <= 60:
                import imageio.v3 as iio

                (self.out / "images").mkdir(exist_ok=True)
                a = np.load(p.xchg / Path(req["image"]).name)
                a = a.astype(np.uint8) * 255 if a.dtype == bool else a
                name = "".join(ch for ch in str(req.get("name")) if ch.isalnum() or ch in "-_")[:40] or "img"
                iio.imwrite(self.out / "images" / f"{p.id:02d}_{p.n_images:02d}_{name}.png", np.asarray(a, dtype=np.uint8))
            return {}
        return self._together(p, op, req)

    def _observe(self, p: Proc, req: dict) -> dict:
        acc = p.acc
        if not acc["cameras"]:
            return {"error": "this program declares cameras: false"}
        declared = acc["cameras"] if isinstance(acc["cameras"], list) else None
        names = req.get("cameras") or declared
        if declared is not None and names and not set(names) <= set(declared):
            return {"error": f"this program declares cameras: {declared}"}
        size = req.get("size")
        if size is not None and not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and 16 <= v <= 1280 for v in size)):
            return {"error": "size is [width, height], 16..1280 px each"}
        rgbd = self.world.rgbd(names, tuple(size) if size else None)
        unknown = [n for n in names or [] if n not in rgbd]
        if unknown:
            return {"error": f"no camera {unknown}: the robot's are {sorted(rgbd)}"}
        p.n_observe += 1
        cams = {}
        for name in names or list(rgbd):
            c = rgbd[name]
            rn = f"o{p.n_observe}_{name}_rgb.npy"
            np.save(p.xchg / rn, c["rgb"])
            dn = None
            if c.get("depth") is not None:
                dn = f"o{p.n_observe}_{name}_depth.npy"
                np.save(p.xchg / dn, c["depth"])
            cams[name] = {"rgb": rn, "depth": dn, "K": np.asarray(c["K"]).tolist(), "D": None if c.get("D") is None else list(c["D"]),
                          "model": c.get("model", "pinhole"), "cam_to_odom": np.asarray(c["cam_to_odom"]).tolist(),
                          **({"cam_to_root": np.asarray(c["cam_to_root"]).tolist()} if c.get("cam_to_root") is not None else {})}  # fmt: skip
        return {"proprio": self._proprio(), "cameras": cams}

    def _models(self, p: Proc, op: str, req: dict) -> dict:
        from chefbot.runtime import astra as A
        from chefbot.runtime import models as M

        acc = p.acc
        if op == "models":
            return {"models": M.model_menu()}
        if op == "llm":
            if not acc["llm"]:
                return {"error": "this program may not call Gemini (its manifest lists no api model, or the run allows none)"}
            imgs = [np.load(p.xchg / Path(n).name) for n in req.get("images") or []]
            self.clock["n_llm"] += 1
            try:
                r = self.gemini(req["model"], str(req.get("prompt", "")), imgs, int(req.get("max_output_tokens") or 1024), req.get("thinking_budget"),
                                req.get("response_schema"), req.get("temperature"), p.usd_left(), self.tag)  # fmt: skip
            except Exception as e:  # noqa: BLE001  (over budget, the API's refusal)
                return {"error": f"{type(e).__name__}: {e}"[:500]}
            p.charge(r["cost_usd"])
            return r
        if op in ("detect", "segment"):
            model = req.get("model", "owlv2" if op == "detect" else "sam2")
            if not acc["vision"] or (isinstance(acc["vision"], list) and model not in acc["vision"]):
                return {"error": f"vision model {model!r} is not available to this program ({acc['vision'] or 'none'})"}
            self.clock["n_vision"] += 1
            vargs = {k: v for k, v in req.items() if k != "op"}
            vargs["image"] = str(p.xchg / Path(req["image"]).name)
            r = self.vision(op, **vargs)
            if op == "segment":
                mn = f"m{self.clock['n_vision']}.npy"
                np.save(p.xchg / mn, np.load(r["masks"]))
                Path(r["masks"]).unlink(missing_ok=True)
                return {"masks": mn}
            return {"detections": r["detections"]}
        try:
            if op == "astra_start":
                if not acc["astra"]:
                    raise A.AstraError("this program may not call Astra (its manifest lists no codex_cli model, or the run allows none)")
                a = A.check(req)
                with self.lock:
                    if self.clock["n_astra"] >= self.limits["astra_calls"]:
                        raise A.AstraError(f"at most {self.limits['astra_calls']} Astra calls per episode")
                    if sum(1 for t in self.tickets.values() if not t.get("collected")) >= self.limits["astra_in_flight"]:
                        raise A.AstraError(f"at most {self.limits['astra_in_flight']} Astra calls in flight; collect one first")
                    self.clock["n_astra"] += 1
                    n = self.clock["n_astra"]
                imgs = [np.load(p.xchg / Path(x).name) for x in a["images"]]
                self.tickets[n] = {"call": A.Call(a, imgs, self.astra_sessions, A.codex_env()), "proc": p.id}
                return {"ticket": n}
            t = self.tickets.get(int(req.get("ticket") or 0))
            if t is None or t["proc"] != p.id:
                raise A.AstraError("unknown ticket")
            if op == "astra_poll" and not t["call"].done():
                return {"ready": False}
            r = t["call"].wait()  # the world went on meanwhile
            if not t.get("collected"):
                t["collected"] = True
                self.clock["astra_s"] += r["latency_s"]
            return {"ready": True, "ok": r.get("ok"), "text": r.get("text"), "json": r.get("json"), "failure": r.get("error"),
                    "latency_s": r.get("latency_s"), "usage": r.get("usage")}  # fmt: skip
        except A.AstraError as e:
            return {"error": str(e)}

    def _together(self, p: Proc, op: str, req: dict) -> dict:
        """Calls, monitors, events, questions (agent-v1)."""
        if op == "call_start":
            c = self.start(str(req.get("name")), p, "call", req.get("args") or None)
            return {"ticket": c.id}
        if op in ("call_poll", "call_cancel"):
            c = self.procs.get(int(req.get("ticket") or 0))
            if c is None or c.parent is not p or c.role != "call":
                return {"error": "unknown ticket"}
            if op == "call_cancel":
                if not c.ended:
                    self.stop(c, f"cancelled by {p.program.ref}")
                return {"result": c.result}
            end = time.monotonic() + min(float(req.get("wait_s") or 0.0), 5.0)
            while not c.ended and time.monotonic() < end:
                time.sleep(0.02)
            return {"ended": c.ended, "result": c.result}
        if op == "monitor_start":
            c = self.start(str(req.get("name")), p, "monitor", req.get("args") or None)
            return {"monitor": c.id}
        if op == "monitor_stop":
            c = self.procs.get(int(req.get("monitor") or 0))
            if c is None or c.parent is not p or c.role != "monitor":
                return {"error": "unknown monitor"}
            if not c.ended:
                self.stop(c, "stopped by its starter")
            return {}
        if op == "events":
            wait = min(float(req.get("wait_s") or 0.0), 5.0)
            with p.cv:
                if not p.events and wait > 0:
                    p.cv.wait(wait)
                out = list(p.events)
                p.events.clear()
            return {"events": out}
        if op == "emit":
            ev = dict(req.get("event") or {})
            if p.parent is not None and isinstance(ev.get("type"), str):
                p.parent.push({**ev, "from": p.program.ref, ("monitor" if p.role == "monitor" else "ticket"): p.id})
            if self.runlog:
                self.runlog.event(self.world.time_s, {**ev, "from": p.program.ref})
            return {}
        if op == "link":
            return {"link": self.world.link, "reason": self.world.link_reason}
        if op == "ask":
            if p.parent is None:
                return {"error": "no one started you to ask"}
            q = {"id": next(self.qids), "answer": None, "event": threading.Event()}
            self.questions[q["id"]] = q
            p.parent.push({"type": "question", "id": q["id"], "question": str(req.get("question"))[:2000], "from": p.program.ref})
            q["event"].wait(min(float(req.get("timeout_s") or 60.0), max(0.0, p.deadline - time.monotonic())))
            return {"answer": q["answer"]}
        if op == "answer":
            q = self.questions.get(int(req.get("id") or 0))
            if q is None:
                return {"error": "unknown question"}
            q["answer"] = str(req.get("text"))[:2000]
            q["event"].set()
            return {}
        return {"error": f"unknown op {op!r}"}

    def close(self) -> None:
        for p in list(self.procs.values()):
            if not p.ended:
                self.stop(p, "episode over")
        for p in self.procs.values():
            p.close()
        self.calls_log.close()
        self.tree.close()
        shutil.rmtree(self.api_dir, ignore_errors=True)


def run_agent(host, task, root_ref: str, out: Path, root: Path | None = None, args: dict | None = None, ledger=None, vision=None,
              limits: dict | None = None, allow: dict | None = None, record: bool = False, tag: str = "", item: str = "",
              seed: int = 0, started: bool = False, robot_log: bool = True, log=print, gemini=None) -> dict:  # fmt: skip
    """Run `root_ref` (a program folder: an agent or a skill, relative to `root`) on the host, to its end.

    host: an FR3 episode host (hosts.make: a SimHost on a world, or a RealHost). task: the world's task (a simulator:
    started at `seed` and scored at the end) or None (the robot: started where it is, unscored). started: the host is
    already started (don't start it again). Returns the result (also out/result.json)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(root or Path.cwd()).resolve()
    host.out = out
    if hasattr(host, "record"):
        host.record = False  # frames are rendered afterwards, from snapshots
    pose = None
    if not started:
        pose = host.start(task, seed) if task is not None else host.start_here()
    if args is None and task is not None:
        args = task.type.skill_args(task) or None
    trace = None
    runlog = RunLog(out / "robot_log.jsonl") if robot_log else None
    holder = {"ref": None}
    late: dict = {}

    def on_step(row, mode, rec, held, meas) -> None:
        nonlocal trace
        ep_ = late.get("ep")
        if ep_ is not None:
            for a in world.actions.collect_ended():  # each ended action is an event to the program that started it
                if a.owner is not None:
                    a.owner.push({"type": "action_ended", **a.info()})
            if ep_.tick_reports and runlog:
                runlog.event(world.time_s, {"type": "tick", "reports": ep_.tick_reports})
                ep_.tick_reports = {}
        if runlog:
            runlog.step(world, row, mode, rec, held, holder["ref"])
        if meas:
            if trace is None:
                trace = open(out / "trace.jsonl", "w")
            trace.write(json.dumps({"t": round(world.time_s, 3), "hold": held, "by": holder["ref"], "mode": mode,
                                    **{k: v for k, v in meas.items()}}, default=_jsonable) + "\n")  # fmt: skip

    world = World(host, on_step=on_step, record=record, log=log)
    ep = late["ep"] = AgentEpisode(world, out, root, ledger, vision, limits, allow, tag, runlog, gemini=gemini)
    t0 = time.time()
    error = None
    try:
        ep.root_proc = ep.start(root_ref, None, "root", args)
        threading.Thread(target=ep.watchdog, daemon=True).start()
        while not ep.done.is_set():
            world.pump(0.05)  # the simulator's renders, on this thread
            holder["ref"] = ep.controller.program.ref if ep.controller else None
            if time.monotonic() > ep.deadline + 5:
                break
    except P.ProgramError as e:
        error = str(e)
    finally:
        t_world = world.time_s  # the episode's end (the world steps on while the programs shut down)
        ep.close()
        world.stop()
        if trace:
            trace.close()
        if runlog:
            runlog.close()
    history = world.history + ([host.measure()] if task is not None else [])
    score = task.type.score(history, task) if task is not None else {}
    r = (ep.root_proc.result if ep.root_proc else None) or {}
    from chefbot.runtime.episode import sandbox_kind

    result = {"item": item, "task": getattr(task, "name", None), "seed": seed, "program": root_ref, **score, "end": r.get("end") or ("error" if error else None),
              "program_error": r.get("error") or error, "returned": r.get("returned"), "robot_time_s": round(t_world, 2),
              "wall_s": round(time.time() - t0, 2), "max_lag_s": round(world.max_lag_s, 3), "model_usd": round(ep.clock["model_usd"], 5),
              "n_llm": ep.clock["n_llm"], "n_vision": ep.clock["n_vision"], "n_astra": ep.clock["n_astra"], "astra_s": round(ep.clock["astra_s"], 2),
              "programs": len(ep.procs), "links": ep.links, "sandbox": sandbox_kind(), "host": type(host).__name__,
              "start_pose": None if pose is None else [pose.x, pose.y, pose.yaw], "platform": platform.system()}  # fmt: skip
    if record and world.snapshots:
        world.render_video()
        host.record = True
        host.save_video("video.mp4")
    (out / "result.json").write_text(json.dumps(result, indent=1, default=_jsonable))
    return result


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)
