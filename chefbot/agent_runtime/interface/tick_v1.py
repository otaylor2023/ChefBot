"""tick-v1: the robot as a ticked runtime, on the FR3 (chefbot-v1's robot). agent-v1 (agent_api.py: calls, monitors,
events, ask, Astra) plus a loop that runs at the world's control rate (15 Hz) inside your program, so reflexes don't
wait on anyone:

    robot.tick()                          one control period: the world's next step (state, your actions, events),
                                          then your monitors, your guards, the models you're waiting on
    robot.bb                              the blackboard: robot.bb.set("plan.grasp", g); robot.bb.get("mon.door_deg");
                                          robot.bb.get(key, age=True) -> (value, seconds since set); bb.fresh(key, max_age)
    robot.event("door_moving", deg=12)    an event your guards, waits and supervisor see (this tick and after)
    robot.base.go_to([x, y, yaw])         actions: start now, return a handle at once (see below); they don't block
    robot.arm.go_to(pose, frame="root")   pose [x, y, z, qw, qx, qy, qz] (or a 4x4): the flange, in "root" (rides
                                          with the base: what act_arm rows give) or "odom"; robot.arm.joints([q1 .. q7])
    robot.gripper.move(width_m, speed_mps=0.05)   the Franka Hand's move (chefbot-v1's gripper_move) ...
    robot.gripper.grasp(force_n=20, speed_mps=0.05)   ... and grasp; robot.gripper.open() = move(0.08)
    robot.monitor_fn(fn, every_ticks=1, budget_ms=5)   fn(robot) each k ticks (or async=True: on a worker thread)
    robot.guard(name, when, response, scope="global", priority=0, cooldown_s=0, then="fail")
    robot.scope(name)                     a context (or Scope node) where scoped guards are watched
    robot.run(tree)                       tick a behavior tree (below) until it ends; optional: you may tick your own
                                          loop instead (while ...: robot.tick())
    robot.skill(name)                     a pinned stepping skill (a tick-v1 skill in your manifest's calls), loaded
                                          into your process: a class with start / step / halt
    robot.llm_start(...) / robot.llm_poll(ticket)      a Gemini call that doesn't block (as llm(); poll each tick)
    robot.observe(cameras, size=(160, 120)) a small, cheap look (K to match)
    robot.supervisor(on, ask, apply)      background Astra, woken by events: at most one call in flight

Time is real: the world goes on at 15 Hz whatever your program does. tick() waits for the world's next step and
tells you if you missed some ("missed" in its return). Keep a tick's work (monitors, guards, tree) well under the
67 ms period; anything slow (a model, segmentation) goes in an async monitor, a model node or a poll.

Actions. `h = robot.base.go_to(...)` returns a handle: h.status is "running", "succeeded", "failed" or "cancelled",
h.reason says why (failed: "timeout", "blocked" (no progress), "halted" (the robot layer refused a command), "offline";
cancelled: "cancelled", "superseded", or why the runtime took the robot back; succeeded "settled": the arm stopped
just short of its target). h.cancel() stops it: the robot holds where it is now (the arm its measured joints, the
base its pose now). h.replace(target) changes the target without stopping. One action per resource (base, arm,
gripper): a new one on a resource supersedes the old. A resource no action drives holds. Actions run at the robot's
speed profile, each control step one chefbot-v1 row through the robot layer (actions.py says how they compose).
Blocking act() / act_arm() / act_base() / act_joints() are not available here (they would stop your loop); a
blocking skill you call (robot.call_start) still holds the robot while it runs, and robot.call_cancel stops it.

The safety floor is the robot's own, below everything and not yours to change (the same on the real robot): its
speed caps, joint limits, the body's keep-out, SafetyStop. A refused command halts the robot for the rest of the run:
your running actions fail ("halted") and you get a "robot_halted" event. If the robot drops off, they fail
("offline"), you get "robot_offline", and "robot_online" when it is back. The base senses no contact: odometry and
the cameras are all it knows.

Guards. A guard is a condition checked every tick, after your monitors, and a response that preempts what it guards:
    robot.guard("back_off", when=lambda r: r.bb.get("mon.gap_m", 9) < 0.3, response=back_off_node,
                scope="crossing", priority=10, cooldown_s=1.0, then="retry")
`when(robot)` must be fast and side-effect free. Guards are checked in priority order (highest first) and the first
that fires wins the tick. A guard scoped "crossing" is watched only while a scope named "crossing" is running (a
Scope node in a tree, or `with robot.scope("crossing"):` in your own loop); "global" always. When one fires, the
actions started inside its scope are cancelled (they hold), its response runs to the end (a tree node, ticked each
tick; or a function, called once), and then, for the scope: "retry" (start the scope's child over), "fail" (the
scope fails) or "continue" (resume it, if its child can resume; else retry). In your own loop (no tree), a firing
raises robot.GuardFired(name, then) out of tick() after the response (except "continue"); catch it.

Behavior tree (optional, all in this module: robot.run(Sequence(...))). Statuses RUNNING, SUCCESS, FAILURE; halting a
node cancels its actions and halts its running children.
    Sequence(*children)       in order; fails on the first failure; remembers where it is
    ReactiveSequence(*ch)     re-checks earlier children (conditions) every tick; one turning false halts the rest
    Fallback(*children)       the first that succeeds
    Parallel(*ch, succeed=k, fail=m)
    Condition(fn)             fn(robot) -> bool, no side effects
    Action(start, check=None) start(robot) -> a handle (or None); RUNNING until the handle ends; check(robot, handle)
                              -> status may decide sooner
    Do(fn)                    fn(robot) once -> SUCCESS (or the status it returns)
    WaitFor(cond_or_event, timeout_s=None, on_timeout=FAILURE)
    Retry(child, n), Timeout(child, s), Invert(child), Scope(name, child)
    Skill(name, **params)     a pinned stepping skill run as a subtree
    FastModel(model, prompt, out, images=(), schema=None, deadline_s=1.5, on_deadline=FAILURE, wait=True)
    Astra(prompt, out, images=(), schema=None, deadline_s=30, on_deadline=FAILURE, effort="low")
                              prompt may be a str or fn(robot) -> str; images: camera names ("wrist", ...) or
                              fn(robot) -> list of arrays; the result (parsed JSON with a schema, else text) goes to
                              robot.bb[out]
    Subtree(name)             a named subtree (robot.subtrees[name] = node): reuse, guard responses

Stepping skills (a tick-v1 skill: skill.yaml `interface: tick-v1`, pinned in your manifest's calls; its main.py
defines `class Skill(tick_v1.SkillBase)`):
    class Skill(SkillBase):
        resumable = False
        def start(self, robot, **params): ...   # claim resources, start actions
        def step(self, robot) -> str: ...      # every tick, never blocking: RUNNING / SUCCESS / FAILURE
        def halt(self, robot): ...             # cancel your actions (the base class cancels those you started)
A skill may run other pinned skills as its own subtrees (robot.skill(name)), stepping and halting them.

Supervisor (background Astra): robot.supervisor(on=["robot_", "guard.", "failure"], ask=fn(robot, events) ->
dict(prompt=..., images=[...], schema=...), apply=fn(robot, result)). Woken by events whose type starts with one of
`on` ("guard.<name>" when a guard fires, "failure" when a tree node fails, "timeout" when a WaitFor times out, and
the runtime's own: "robot_halted", "robot_offline", "robot_online", "action_ended", "done" of a call ...). At most one call in flight; its result is
applied at a tick boundary; the tree never waits on it.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_api  # noqa: E402
from agent_api import Robot as _AgentRobot  # noqa: E402
from skill_api import EpisodeOver, _guard, _with_root  # noqa: E402,F401

RUNNING, SUCCESS, FAILURE = "running", "success", "failure"
HZ = 15.0
EVENTS_KEPT = 200


class GuardFired(Exception):
    """A guard fired inside your scope (your own loop, no tree): its response has run; `then` says what's next."""

    def __init__(self, name: str, then: str):
        super().__init__(f"guard {name} fired ({then})")
        self.name, self.then = name, then


# -- the blackboard ---------------------------------------------------------------------------


class Blackboard:
    """Values by key, each with the world time it was set."""

    def __init__(self, clock):
        self._v: dict[str, tuple[object, float]] = {}
        self._clock = clock

    def set(self, key: str, value) -> None:
        self._v[key] = (value, self._clock())

    def update(self, values: dict) -> None:
        """Several keys at once (a plan), all with the same time."""
        t = self._clock()
        for k, v in values.items():
            self._v[k] = (v, t)

    def get(self, key: str, default=None, age: bool = False):
        if key not in self._v:
            return (default, float("inf")) if age else default
        v, t = self._v[key]
        return (v, self._clock() - t) if age else v

    def age(self, key: str) -> float:
        return self._clock() - self._v[key][1] if key in self._v else float("inf")

    def fresh(self, key: str, max_age: float) -> bool:
        return self.age(key) <= max_age

    def keys(self, prefix: str = "") -> list[str]:
        return [k for k in self._v if k.startswith(prefix)]

    def __contains__(self, key: str) -> bool:
        return key in self._v


# -- actions ----------------------------------------------------------------------------------


class ActionHandle:
    def __init__(self, robot: "Robot", info: dict, scopes: tuple):
        self.robot, self.id, self.resource = robot, info["id"], info["resource"]
        self.status, self.reason, self.error = info["status"], info.get("reason"), info.get("error")
        self.scopes = scopes  # the scopes running when it started (a guard firing in one cancels it)

    @property
    def done(self) -> bool:
        return self.status != RUNNING

    def cancel(self) -> None:
        if not self.done:
            self._set(self.robot._call("action_cancel", id=self.id)["action"])

    def replace(self, target, frame: str | None = None) -> "ActionHandle":
        target = target if isinstance(target, dict) else _list(target)
        self._set(self.robot._call("action_replace", id=self.id, target=target, frame=frame)["action"])
        return self

    def _set(self, info: dict) -> None:
        self.status, self.reason, self.error = info["status"], info.get("reason"), info.get("error")

    def __repr__(self) -> str:
        return f"<action {self.id} {self.resource} {self.status}{' ' + self.reason if self.reason else ''}>"


class _Base:
    def __init__(self, robot):
        self.r = robot

    def go_to(self, pose, timeout_s: float | None = None) -> ActionHandle:
        """The robot root to [x, y, yaw] in odom."""
        return self.r._start("base", pose, None, timeout_s)


class _Arm:
    def __init__(self, robot):
        self.r = robot

    def go_to(self, pose, frame: str = "root", timeout_s: float | None = None) -> ActionHandle:
        """The flange to [x, y, z, qw, qx, qy, qz] (or a 4x4) in "root" (rides with the base) or "odom", by the arm's IK."""
        p = np.asarray(pose, dtype=float)
        if p.shape == (4, 4):
            p = np.array([*p[:3, 3], *_quat_wxyz(p[:3, :3])])
        return self.r._start("arm", p, frame, timeout_s)

    def joints(self, q, timeout_s: float | None = None) -> ActionHandle:
        """The arm's seven joints to q (rad), no IK."""
        return self.r._start("arm", q, "joints", timeout_s)


class _Gripper:
    def __init__(self, robot):
        self.r = robot

    def move(self, width_m: float, speed_mps: float = 0.05, timeout_s: float | None = None) -> ActionHandle:
        """The Franka Hand's move: the fingers to width_m apart (0 .. 0.08) at speed_mps (chefbot-v1's gripper_move).
        Done when the fingers stop. Stopped short on something, it holds that width with little force: it doesn't
        squeeze (use grasp to hold things)."""
        return self.r._start("gripper", {"kind": "move", "width_m": float(width_m), "speed_mps": float(speed_mps)}, None, timeout_s)

    def grasp(self, force_n: float = 20.0, speed_mps: float = 0.05, timeout_s: float | None = None) -> ActionHandle:
        """The Franka Hand's grasp: close until the fingers stop on something, then hold force_n (0.1 .. 70 N)."""
        return self.r._start("gripper", {"kind": "grasp", "force_n": float(force_n), "speed_mps": float(speed_mps)}, None, timeout_s)

    def open(self, speed_mps: float = 0.05, timeout_s: float | None = None) -> ActionHandle:
        return self.move(0.08, speed_mps, timeout_s)


# -- the robot --------------------------------------------------------------------------------


class Robot(_AgentRobot):
    GuardFired = GuardFired

    def __init__(self, xchg, req_out, resp_in):
        super().__init__(xchg, req_out, resp_in)
        self.t, self.step, self.missed, self.state = 0.0, -1, 0, {}
        self.bb = Blackboard(lambda: self.t)
        self.base, self.arm, self.gripper = _Base(self), _Arm(self), _Gripper(self)
        self.events_log: list[dict] = []  # the last EVENTS_KEPT events (the runtime's and yours), oldest first
        self.new_events: list[dict] = []  # those that arrived this tick
        self._pending_events: list[dict] = []
        self._actions: dict[int, ActionHandle] = {}
        self._monitors: list[dict] = []
        self._pool: cf.ThreadPoolExecutor | None = None
        self._guards: list[dict] = []
        self._scopes: list[str] = []  # the scopes being entered now (with robot.scope, or a Scope node's tick), outermost first
        self._tree_scopes: set[str] = set()  # Scope nodes running in the tree (they stay active between their ticks)
        self._fired: dict | None = None  # the guard firing this tick (for the tree, or your loop)
        self._responding: dict | None = None  # a guard response being ticked in your own loop
        self._polls: list = []  # (ticket kind, ticket, callback): model calls checked each tick
        self._sup: dict | None = None
        self._report: dict = {}
        self.subtrees: dict[str, "Node"] = {}
        self._skills = json.loads(os.environ.get("TICK_SKILLS") or "{}")
        self._skill_classes: dict[str, type] = {}
        self.tick_ms: dict[str, float] = {}

    # -- the loop -----------------------------------------------------------------------

    def tick(self) -> dict:
        """One control period: wait for the world's next step, then run monitors, guards and model polls. Returns
        {"t", "step", "missed", "proprio", "events"}. In your own loop, a guard firing in a running scope raises
        GuardFired here (after its response), unless it said "continue"."""
        r = self._call("tick", after=self.step, report=self._report)
        self._report = {}
        self.step, self.t, self.missed = int(r["step"]), float(r["t"]), int(r.get("missed", 0))
        proprio = _with_root(r["proprio"]) if "base_pose_odom" in (r.get("proprio") or {}) else r.get("proprio")
        self.state = {"t": self.t, "step": self.step, "missed": self.missed, "proprio": proprio, "link": r.get("link", "online")}
        self.bb.set("obs.proprio", proprio)
        for a in r.get("actions") or []:
            h = self._actions.get(a["id"])
            if h is not None:
                h._set(a)
        self.new_events = [e for e in (r.get("events") or [])] + self._pending_events
        self._pending_events = []
        self._log_events(self.new_events)
        t0 = time.perf_counter()
        self._run_monitors()
        t1 = time.perf_counter()
        self._poll()
        t2 = time.perf_counter()
        self._fired = self._check_guards()
        t3 = time.perf_counter()
        self.tick_ms = {"monitors": round(1000 * (t1 - t0), 2), "models": round(1000 * (t2 - t1), 2), "guards": round(1000 * (t3 - t2), 2)}
        self._report.update({"tick_ms": self.tick_ms, "scopes": list(self._scopes)})
        if self.missed:
            self._report["missed"] = self.missed
        if self._fired is not None:
            self._report["guard"] = self._fired["name"]
            if not self._in_tree:  # your own loop: run the response now, then tell you
                self._respond_inline(self._fired)
        self.state["events"] = self.new_events
        return self.state

    _in_tree = False

    def run(self, tree: "Node", max_s: float | None = None) -> str:
        """Tick `tree` until it ends (or max_s of world time): its status."""
        root = Scope("global", tree)
        self._in_tree, t_end = True, None
        try:
            while True:
                self.tick()
                if t_end is None and max_s is not None:
                    t_end = self.t + max_s
                st = root.tick(self)
                self._report["path"] = root.path()
                if st != RUNNING:
                    return st
                if t_end is not None and self.t >= t_end:
                    root.halt(self)
                    return FAILURE
        finally:
            self._in_tree = False

    # -- events -------------------------------------------------------------------------

    def event(self, type: str, **data) -> None:
        """An event in your own program (guards, waits, the supervisor see it from this tick on). emit() still
        sends one to whoever started you."""
        e = {"t": self.t, "type": str(type), "from": "self", **data}
        self.new_events.append(e)
        self._log_events([e])

    def events_since(self, t: float, type: str | None = None) -> list[dict]:
        return [e for e in self.events_log if e["t"] >= t and (type is None or e["type"] == type)]

    def _log_events(self, evs: list[dict]) -> None:
        if not evs:
            return
        self.events_log.extend(evs)
        del self.events_log[:-EVENTS_KEPT]
        if self._sup is not None:
            for e in evs:
                if any(str(e.get("type", "")).startswith(p) for p in self._sup["on"]):
                    self._sup["pending"].append(e)

    # -- actions ------------------------------------------------------------------------

    def _start(self, resource: str, target, frame, timeout_s) -> ActionHandle:
        target = target if isinstance(target, dict) else _list(target)
        info = self._call("action_start", resource=resource, target=target, frame=frame, timeout_s=timeout_s)["action"]
        h = ActionHandle(self, info, tuple(self._scopes))
        self._actions[h.id] = h
        return h

    def running_actions(self, scope: str | None = None) -> list[ActionHandle]:
        return [h for h in self._actions.values() if not h.done and (scope is None or scope in h.scopes)]

    def cancel_actions(self, scope: str | None = None) -> None:
        """Cancel every running action (or those started inside `scope`): each holds where it is."""
        for h in self.running_actions(scope):
            h.cancel()

    # -- monitors -----------------------------------------------------------------------

    def monitor_fn(self, fn, every_ticks: int = 1, budget_ms: float = 5.0, name: str | None = None, async_: bool = False, **kw) -> None:
        """fn(robot) every `every_ticks` ticks. Over budget: skipped for as many ticks as it overran by (logged). With
        async_=True (or async=True) it runs on a worker thread whenever the last run has finished: put slow work there;
        it writes its results to robot.bb itself (their ages show how stale they are)."""
        async_ = bool(async_ or kw.get("async"))
        self._monitors.append({"fn": fn, "every": max(1, int(every_ticks)), "budget": float(budget_ms), "name": name or getattr(fn, "__name__", "monitor"),
                               "async": async_, "skip": 0, "future": None, "overruns": 0})  # fmt: skip

    def _run_monitors(self) -> None:
        for m in self._monitors:
            if m["async"]:
                f = m["future"]
                if f is not None and f.done():
                    exc = f.exception()
                    if exc is not None:
                        self.log(f"[tick] async monitor {m['name']} raised {type(exc).__name__}: {exc}")
                    m["future"] = None
                if m["future"] is None and self.step % m["every"] == 0:
                    if self._pool is None:
                        self._pool = cf.ThreadPoolExecutor(2, thread_name_prefix="monitor")
                    m["future"] = self._pool.submit(m["fn"], self)
                continue
            if m["skip"] > 0:
                m["skip"] -= 1
                continue
            if self.step % m["every"]:
                continue
            t0 = time.perf_counter()
            m["fn"](self)
            ms = 1000 * (time.perf_counter() - t0)
            if ms > m["budget"]:
                m["overruns"] += 1
                m["skip"] = int(ms // max(m["budget"], 1e-3))
                self._report.setdefault("monitor_overruns", {})[m["name"]] = round(ms, 1)

    # -- guards -------------------------------------------------------------------------

    def guard(self, name: str, when, response, scope: str = "global", priority: float = 0.0, cooldown_s: float = 0.0, then: str = "fail") -> None:
        if then not in ("retry", "fail", "continue"):
            raise ValueError("then is retry, fail or continue")
        self._guards.append({"name": name, "when": when, "response": response, "scope": scope, "priority": float(priority),
                             "cooldown": float(cooldown_s), "then": then, "last": -1e9})  # fmt: skip
        self._guards.sort(key=lambda g: -g["priority"])

    @contextlib.contextmanager
    def scope(self, name: str):
        """Guards scoped `name` are watched while this runs (your own loop)."""
        self._scopes.append(name)
        try:
            yield
        finally:
            self._scopes.remove(name)

    def _check_guards(self) -> dict | None:
        active = {"global", *self._scopes, *self._tree_scopes}
        if self._responding is not None:  # only a higher-priority guard can preempt a response
            active = {g["scope"] for g in self._guards if g["priority"] > self._responding["priority"]} & active
        for g in self._guards:
            if g["scope"] not in active or self.t - g["last"] < g["cooldown"]:
                continue
            if self._responding is not None and g["priority"] <= self._responding["priority"]:
                continue
            try:
                hit = bool(g["when"](self))
            except Exception as e:  # noqa: BLE001
                self.log(f"[tick] guard {g['name']} raised {type(e).__name__}: {e}")
                hit = False
            if hit:
                g["last"] = self.t
                self.event(f"guard.{g['name']}", scope=g["scope"], then=g["then"])
                self.cancel_actions(None if g["scope"] == "global" else g["scope"])
                return g
        return None

    def _respond_inline(self, g: dict) -> None:
        """Your own loop: the response now (a node ticked to its end, or a function), then GuardFired."""
        self._responding = g
        try:
            resp = g["response"]
            if isinstance(resp, Node):
                resp.reset()
                while resp.tick(self) == RUNNING:
                    self.tick()
            elif callable(resp):
                resp(self)
        finally:
            self._responding = None
        if g["then"] != "continue":
            raise GuardFired(g["name"], g["then"])

    # -- models -------------------------------------------------------------------------

    def llm_start(self, model: str, prompt: str, images: list[np.ndarray] | None = None, max_output_tokens: int = 1024,
                  thinking_budget: int | None = None, response_schema: dict | None = None, temperature: float | None = None) -> int:  # fmt: skip
        """As llm(), started: poll it with llm_poll(ticket) (None until it's back)."""
        imgs = [self._put(np.asarray(i)) for i in images or []]
        return int(self._call("llm_start", model=model, prompt=prompt, images=imgs, max_output_tokens=max_output_tokens,
                              thinking_budget=thinking_budget, response_schema=response_schema, temperature=temperature)["ticket"])  # fmt: skip

    def llm_poll(self, ticket: int) -> dict | None:
        r = self._call("llm_poll", ticket=int(ticket))
        return None if not r.get("ready") else r

    def poll_each_tick(self, kind: str, ticket: int, callback) -> None:
        """Check a model call every tick (kind "llm" or "astra"); callback(robot, result) when it's back."""
        self._polls.append((kind, ticket, callback))

    def _poll(self) -> None:
        keep = []
        for kind, ticket, cb in self._polls:
            res = self.llm_poll(ticket) if kind == "llm" else self.astra_poll(ticket)
            if res is None:
                keep.append((kind, ticket, cb))
            else:
                cb(self, res)
        self._polls = keep
        self._supervise()

    def supervisor(self, on: list[str], ask, apply) -> None:
        """Background Astra, woken by events whose type starts with one of `on`. ask(robot, events) -> {"prompt",
        "images"?, "schema"?, "effort"?} (or None: not now); apply(robot, result) at a tick boundary."""
        self._sup = {"on": list(on), "ask": ask, "apply": apply, "pending": [], "ticket": None}

    def _supervise(self) -> None:
        s = self._sup
        if s is None or s["ticket"] is not None or not s["pending"]:
            return
        events, s["pending"] = s["pending"], []
        q = s["ask"](self, events)
        if not q:
            return
        s["ticket"] = self.astra_start(q["prompt"], q.get("images"), q.get("schema"), q.get("effort", "low"))

        def done(robot, res):
            s["ticket"] = None
            s["apply"](robot, res)

        self._polls.append(("astra", s["ticket"], done))

    # -- skills and looks ----------------------------------------------------------------

    def skill(self, name: str) -> type:
        """The pinned stepping skill `name`'s Skill class (loaded once)."""
        if name not in self._skill_classes:
            d = self._skills.get(name)
            if d is None:
                raise ValueError(f"no stepping skill {name!r}: your manifest's tick-v1 skills are {sorted(self._skills) or 'none'}")
            spec = importlib.util.spec_from_file_location(f"tick_skill_{name}", str(Path(d) / "main.py"), submodule_search_locations=[d])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            sys.path.insert(0, d)
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.path.remove(d)
            self._skill_classes[name] = mod.Skill
        return self._skill_classes[name]

    def _blocking(self, *_a, **_k):
        raise RuntimeError("tick-v1 programs move with actions (robot.base / robot.arm / robot.gripper), not blocking act calls")

    act = act_arm = act_base = act_joints = _blocking


# -- the behavior tree -----------------------------------------------------------------------


class Node:
    name = ""

    def __init__(self):
        self.status = None

    def tick(self, robot: Robot) -> str:
        raise NotImplementedError

    def halt(self, robot: Robot) -> None:
        self.status = None

    def reset(self) -> None:
        self.status = None

    def resume(self, robot: Robot) -> bool:
        """After a guard said "continue": True if this node picks up where it was (else its scope starts over)."""
        return False

    def path(self) -> str:
        return type(self).__name__ + (f"({self.name})" if self.name else "")

    def _set(self, st: str) -> str:
        self.status = st
        return st


class _Composite(Node):
    def __init__(self, *children: Node, name: str = ""):
        super().__init__()
        self.children, self.i, self.name = list(children), 0, name

    def halt(self, robot):
        for c in self.children:
            if c.status == RUNNING:
                c.halt(robot)
        super().halt(robot)

    def reset(self):
        super().reset()
        self.i = 0
        for c in self.children:
            c.reset()

    def path(self) -> str:
        running = [c for c in self.children if c.status == RUNNING]
        return super().path() + ("/" + running[0].path() if running else "")


class Sequence(_Composite):
    def tick(self, robot):
        while self.i < len(self.children):
            st = self.children[self.i].tick(robot)
            if st == RUNNING:
                return self._set(RUNNING)
            if st == FAILURE:
                robot.event("failure", node=self.children[self.i].path())
                self.i = 0
                return self._set(FAILURE)
            self.i += 1
        self.i = 0
        return self._set(SUCCESS)


class ReactiveSequence(_Composite):
    def tick(self, robot):
        for k, c in enumerate(self.children):
            st = c.tick(robot)
            if st == FAILURE:
                for later in self.children[k + 1:]:
                    if later.status == RUNNING:
                        later.halt(robot)
                robot.event("failure", node=c.path())
                return self._set(FAILURE)
            if st == RUNNING:
                for later in self.children[k + 1:]:
                    if later.status == RUNNING:
                        later.halt(robot)
                return self._set(RUNNING)
        return self._set(SUCCESS)


class Fallback(_Composite):
    def tick(self, robot):
        while self.i < len(self.children):
            st = self.children[self.i].tick(robot)
            if st == RUNNING:
                return self._set(RUNNING)
            if st == SUCCESS:
                self.i = 0
                return self._set(SUCCESS)
            self.i += 1
        self.i = 0
        return self._set(FAILURE)


class Parallel(_Composite):
    def __init__(self, *children, succeed: int | None = None, fail: int = 1, name: str = ""):
        super().__init__(*children, name=name)
        self.k, self.m = succeed if succeed is not None else len(children), fail

    def tick(self, robot):
        sts = [c.tick(robot) if c.status != SUCCESS else SUCCESS for c in self.children]
        if sts.count(SUCCESS) >= self.k or sts.count(FAILURE) >= self.m:
            self.halt(robot)
            ok = sts.count(SUCCESS) >= self.k
            for c in self.children:
                c.reset()
            return self._set(SUCCESS if ok else FAILURE)
        return self._set(RUNNING)


class Condition(Node):
    def __init__(self, fn, name: str = ""):
        super().__init__()
        self.fn, self.name = fn, name or getattr(fn, "__name__", "")

    def tick(self, robot):
        return self._set(SUCCESS if self.fn(robot) else FAILURE)


class Do(Node):
    def __init__(self, fn, name: str = ""):
        super().__init__()
        self.fn, self.name = fn, name or getattr(fn, "__name__", "")

    def tick(self, robot):
        st = self.fn(robot)
        return self._set(st if st in (RUNNING, SUCCESS, FAILURE) else SUCCESS)


class Action(Node):
    def __init__(self, start, check=None, name: str = ""):
        super().__init__()
        self.start_fn, self.check, self.name, self.h = start, check, name or getattr(start, "__name__", ""), None

    def tick(self, robot):
        if self.status != RUNNING:
            self.h = self.start_fn(robot)
        if self.check is not None:
            st = self.check(robot, self.h)
            if st in (SUCCESS, FAILURE):
                if self.h is not None:
                    self.h.cancel()
                return self._set(st)
        if self.h is None or not self.h.done:
            return self._set(RUNNING)
        return self._set(SUCCESS if self.h.status == "succeeded" else FAILURE)

    def halt(self, robot):
        if self.h is not None:
            self.h.cancel()
        super().halt(robot)

    def resume(self, robot) -> bool:
        self.status = None  # start the action again from where the robot is
        return True


class WaitFor(Node):
    def __init__(self, cond, timeout_s: float | None = None, on_timeout: str = FAILURE, name: str = ""):
        """cond: fn(robot) -> bool, or an event type (it happened since this node started)."""
        super().__init__()
        self.cond, self.timeout, self.on_timeout, self.t0 = cond, timeout_s, on_timeout, None
        self.name = name or (cond if isinstance(cond, str) else getattr(cond, "__name__", ""))

    def tick(self, robot):
        if self.status != RUNNING:
            self.t0 = robot.t
        hit = robot.events_since(self.t0, self.cond) if isinstance(self.cond, str) else self.cond(robot)
        if hit:
            return self._set(SUCCESS)
        if self.timeout is not None and robot.t - self.t0 >= self.timeout:
            robot.event("timeout", node=self.path())
            return self._set(self.on_timeout)
        return self._set(RUNNING)

    def resume(self, robot) -> bool:
        return True


class _Decorator(Node):
    def __init__(self, child: Node, name: str = ""):
        super().__init__()
        self.child, self.name = child, name

    def halt(self, robot):
        if self.child.status == RUNNING:
            self.child.halt(robot)
        super().halt(robot)

    def reset(self):
        super().reset()
        self.child.reset()

    def path(self) -> str:
        return super().path() + ("/" + self.child.path() if self.child.status == RUNNING else "")


class Retry(_Decorator):
    def __init__(self, child, n: int, name: str = ""):
        super().__init__(child, name)
        self.n, self.k = int(n), 0

    def tick(self, robot):
        st = self.child.tick(robot)
        if st == FAILURE and self.k + 1 < self.n:
            self.k += 1
            self.child.reset()
            return self._set(RUNNING)
        if st != RUNNING:
            self.k = 0
        return self._set(st)


class Timeout(_Decorator):
    def __init__(self, child, s: float, name: str = ""):
        super().__init__(child, name)
        self.s, self.t0 = float(s), None

    def tick(self, robot):
        if self.status != RUNNING:
            self.t0 = robot.t
        if robot.t - self.t0 >= self.s:
            self.child.halt(robot)
            robot.event("timeout", node=self.path())
            return self._set(FAILURE)
        return self._set(self.child.tick(robot))


class Invert(_Decorator):
    def tick(self, robot):
        st = self.child.tick(robot)
        return self._set({SUCCESS: FAILURE, FAILURE: SUCCESS}.get(st, st))


class Scope(_Decorator):
    """Guards scoped `name` are watched while this runs; a firing cancels the actions started inside it, runs the
    guard's response, then retries, fails or continues this scope's child."""

    def __init__(self, name: str, child: Node):
        super().__init__(child, name)
        self.responding = None

    def tick(self, robot):
        if self.status != RUNNING:
            self.responding = None
        robot._scopes.append(self.name)
        try:
            g = robot._fired
            if g is not None and g["scope"] == self.name:
                robot._fired = None  # this scope takes it
                if self.child.status == RUNNING:
                    self.child.halt(robot)
                self.responding = g
                resp = g["response"]
                if isinstance(resp, Node):
                    resp.reset()
                elif callable(resp):
                    resp(robot)
                    resp = None
                self.responding = {**g, "node": resp}
            if self.responding is not None:
                node = self.responding.get("node")
                st = node.tick(robot) if node is not None else SUCCESS
                if st == RUNNING:
                    return self._mark(robot, RUNNING)
                then, self.responding = self.responding["then"], None
                if then == "fail":
                    return self._mark(robot, FAILURE)
                if then == "continue" and self.child.resume(robot):
                    pass
                else:
                    self.child.reset()
            return self._mark(robot, self.child.tick(robot))
        finally:
            robot._scopes.remove(self.name)

    def _mark(self, robot, st: str) -> str:
        (robot._tree_scopes.add if st == RUNNING else robot._tree_scopes.discard)(self.name)
        return self._set(st)

    def halt(self, robot):
        robot.cancel_actions(self.name if self.name != "global" else None)
        robot._tree_scopes.discard(self.name)
        self.responding = None
        super().halt(robot)


class Subtree(Node):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def _node(self, robot) -> Node:
        return robot.subtrees[self.name]

    def tick(self, robot):
        return self._set(self._node(robot).tick(robot))

    def halt(self, robot):
        n = robot.subtrees.get(self.name)
        if n is not None and n.status == RUNNING:
            n.halt(robot)
        super().halt(robot)


class SkillBase:
    """A stepping skill: start once, step every tick (never blocking), halt to stop. The base class's halt cancels
    the actions started while it ran."""

    resumable = False

    def __init__(self):
        self._handles: list[ActionHandle] = []

    def start(self, robot: Robot, **params) -> None:
        pass

    def step(self, robot: Robot) -> str:
        return SUCCESS

    def halt(self, robot: Robot) -> None:
        for h in self._handles:
            h.cancel()

    def resume(self, robot: Robot) -> None:
        pass


class Skill(Node):
    def __init__(self, name: str, **params):
        super().__init__()
        self.name, self.params, self.inst = name, params, None

    def tick(self, robot):
        if self.status != RUNNING:
            cls = robot.skill(self.name)
            self.inst = cls()
            before = set(robot._actions)
            params = {k: (v(robot) if callable(v) else v) for k, v in self.params.items()}
            self.inst.start(robot, **params)
            self.inst._handles = [robot._actions[i] for i in robot._actions if i not in before]
        before = set(robot._actions)
        st = self.inst.step(robot)
        self.inst._handles += [robot._actions[i] for i in robot._actions if i not in before]
        return self._set(st if st in (RUNNING, SUCCESS, FAILURE) else SUCCESS)

    def halt(self, robot):
        if self.inst is not None:
            self.inst.halt(robot)
        super().halt(robot)

    def resume(self, robot) -> bool:
        if self.inst is not None and self.inst.resumable:
            self.inst.resume(robot)
            self.status = RUNNING
            return True
        return False


class _ModelNode(Node):
    def __init__(self, prompt, out: str, images=(), schema=None, deadline_s: float = 1.5, on_deadline=FAILURE, wait: bool = True, name: str = ""):
        super().__init__()
        self.prompt, self.out, self.images, self.schema = prompt, out, images, schema
        self.deadline, self.on_deadline, self.wait, self.name = float(deadline_s), on_deadline, wait, name or out
        self.ticket, self.t0, self.result = None, None, None

    def _inputs(self, robot):
        prompt = self.prompt(robot) if callable(self.prompt) else str(self.prompt)
        if callable(self.images):
            imgs = list(self.images(robot))
        elif self.images:
            obs = robot.observe(tuple(self.images))
            imgs = [obs["cameras"][c]["rgb"] for c in self.images]
        else:
            imgs = []
        return prompt, imgs

    def tick(self, robot):
        if self.status != RUNNING:
            self.t0, self.result = robot.t, None
            self.ticket = self._begin(robot, *self._inputs(robot))
            node = self

            def got(r, res):
                node.result = res
                r.bb.set(node.out, node._value(res))

            robot.poll_each_tick(self._kind, self.ticket, got)
            if not self.wait:
                return self._set(SUCCESS)
        if self.result is not None:
            return self._set(SUCCESS if self._ok(self.result) else FAILURE)
        if robot.t - self.t0 >= self.deadline:
            if self.on_deadline in (SUCCESS, FAILURE):
                return self._set(self.on_deadline)
            robot.bb.set(self.out, self.on_deadline)  # a default value
            return self._set(SUCCESS)
        return self._set(RUNNING)


class FastModel(_ModelNode):
    """A Gemini call with a deadline: for a decision inside a time window."""

    _kind = "llm"

    def __init__(self, model: str, prompt, out: str, images=(), schema=None, deadline_s: float = 1.5, on_deadline=FAILURE, wait: bool = True, name: str = ""):
        super().__init__(prompt, out, images, schema, deadline_s, on_deadline, wait, name)
        self.model = model

    def _begin(self, robot, prompt, imgs):
        return robot.llm_start(self.model, prompt, imgs, response_schema=self.schema)

    def _value(self, res):
        return res.get("json") if self.schema is not None and res.get("json") is not None else res.get("text")

    def _ok(self, res):
        return not res.get("error")


class Astra(_ModelNode):
    """An Astra call (decision point): its parsed answer (with a schema) or text goes to robot.bb[out]."""

    _kind = "astra"

    def __init__(self, prompt, out: str, images=(), schema=None, deadline_s: float = 30.0, on_deadline=FAILURE, effort: str = "low", wait: bool = True, name: str = ""):
        super().__init__(prompt, out, images, schema, deadline_s, on_deadline, wait, name)
        self.effort = effort

    def _begin(self, robot, prompt, imgs):
        return robot.astra_start(prompt, imgs, self.schema, self.effort)

    def _value(self, res):
        return res.get("json") if self.schema is not None and res.get("json") is not None else res.get("text")

    def _ok(self, res):
        return bool(res.get("ok", True))


# -- helpers ----------------------------------------------------------------------------------


def _list(v) -> list:
    return [float(x) for x in np.atleast_1d(np.asarray(v, dtype=float)).ravel()]


def _quat_wxyz(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(R, dtype=float)).as_quat()
    return [float(w), float(x), float(y), float(z)] if w >= 0 else [float(-w), float(-x), float(-y), float(-z)]


def _main() -> None:
    """Entry point: python -I tick_v1.py <program_dir> <xchg_dir> (agent_api's, with this Robot). A program's
    `import tick_v1` gets this very module (not a second copy, whose classes wouldn't be these)."""
    sys.modules["tick_v1"] = sys.modules[__name__]
    agent_api.Robot = Robot
    agent_api._main()


if __name__ == "__main__":
    _main()
