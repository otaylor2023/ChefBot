"""Run the agent on a task (AGENT_SPEC §12).

    python -m chefbot.scripts.run_agent --task chefbot/jobs/fried_egg.yaml
    python -m chefbot.scripts.run_agent --task chefbot/jobs/breakfast.yaml --seed 3 --model anthropic/claude-opus-5.5
    python -m chefbot.scripts.run_agent --task chefbot/jobs/fried_egg.yaml --agent kitchen_planner

`--agent` picks the agent (chefbot/agents/<name>: its harness, prompts and settings); kitchen_planner by default.

`--env symbolic` (default) runs in the symbolic kitchen: no simulator, same
agent, tools and run log. Writes runs/<date>_<task>_s<seed>/ with report.html,
and says whether the dish is done by the task's ground-truth `success` rules.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import yaml

from chefbot import agents, library
from chefbot.agent.check.checker import StateChecker, UncheckedJudge
from chefbot.agent.config import LoopConfig
from chefbot.agent.logging.run_log import git_commit
from chefbot.agent.loop.llm import OpenRouterClient
from chefbot.agent.plan.model import Plan
from chefbot.agent.tools.plan_tools import terminal_operator
from chefbot.agent.world.map import WorldMap
from chefbot.interface import INTERFACES
from chefbot.scripts.view_conversation import conversation_html
from chefbot.scripts.view_run import load, load_planner, report_html, summary

REPO = Path(__file__).resolve().parents[2]


def _plain(v):
    if hasattr(v, "__dataclass_fields__") or hasattr(v, "__dict__") and not isinstance(v, type):
        return {k: _plain(x) for k, x in vars(v).items() if not k.startswith("_")}
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    if isinstance(v, float):
        return round(v, 3)
    return v if v is None or isinstance(v, (str, int, bool)) else str(v)


# Planner prompt sections, added when the session offers the skill (as the executor's, plan_loop/context.py).
PLANNER_SECTIONS = {"crack": "planner_eggs.md", "cut": "planner_abstract.md"}


def planner_sections(prompts_dir: Path, run_session) -> str:
    """The planner.md sections for the skills in PLANNER_SECTIONS the session offers (crack: chefbot RoboCasa runs)."""
    offered = {s.name for s in run_session.skills}
    return "".join((Path(prompts_dir) / section).read_text() for name, section in PLANNER_SECTIONS.items() if name in offered)


def belief_snapshot(session, world_map) -> dict:
    """The agent's belief after a turn, for belief.jsonl: its map (every entry with all its fields, so a confidence or
    last_seen added to MapEntry comes along), where it thinks objects are and why (KitchenBelief), what it thinks it
    holds and which map objects it has given up on. Only the agent's own records, never the env's truth."""
    nav = getattr(getattr(session, "registry", None), "tools", None)
    kitchen = getattr(nav, "kitchen", None)
    fixtures, objects = {}, {}
    for e in world_map.list():
        spec = {k: _plain(v) for k, v in vars(e).items() if k not in ("name", "kind") and v is not None}
        if "inside" in spec:
            spec["in"] = spec.pop("inside")
        (fixtures if e.kind == "fixture" else objects)[e.name] = spec
    try:
        missing = sorted(nav.missing()) if nav is not None and hasattr(nav, "missing") else []
    except Exception:
        missing = []
    pose = None
    try:
        p = session.robot.get_base_pose()
        pose = {"x": round(float(p.x), 3), "y": round(float(p.y), 3), "yaw": round(float(p.yaw), 3)}
    except Exception:
        pass
    return {"turn": getattr(session, "turn", 0), "t": _plain(session.clock.now()) if getattr(session, "clock", None) else None,
            "map": {"fixtures": fixtures, "objects": objects},
            "where": _plain(getattr(kitchen, "where", {}) or {}), "states": _plain(getattr(kitchen, "states", {}) or {}),
            "held": _plain(getattr(nav, "held", None)), "missing": missing, "pose": pose}


def _short(text: str, width: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def run(
    task_path: Path,
    seed: int = 0,
    out: Path = Path("runs"),
    config: LoopConfig | None = None,
    llm=None,
    judge=None,
    operator=terminal_operator,
    quiet: bool = False,
    noise: str = "task",
    env: str = "symbolic",
    video: bool | None = None,
    video_speed: int = 2,
    agent: str = agents.DEFAULT,
    interface: str | None = None,
    env_options: dict | None = None,
    plan_from: str = "job",
    prompt: str | None = None,
    planner_llm=None,
    user=None,
    memory: Path | None = None,
    memory_age_h: float | None = None,
    narrate: bool = False,
    lessons: Path | None = None,
    reflect: bool = True,
) -> dict:
    """env_options: the real robot's (--env real): dry_run, confirm, url, speed, model_usd; env (a stand-in for
    RealEnv, for tests). plan_from: "job" (the task file's plan) or "prompt" (the planner plans from the request:
    `prompt`, else the task file's `prompt:`; request_replan then calls the planner again). user(question) -> answer:
    who answers the planner's questions (None: nobody). lessons: the lessons file (agent/memory/lessons.py), loaded
    at the start if it exists and this run merged into it at the end. narrate: the planner and the executor say what they are doing
    and why before each call (prompts narrate.md, planner_narrate.md; scripts/chat.py). video: record the run
    (video.mp4 + video_marks.json, one mark per turn); None: on in RoboCasa, off elsewhere. Every run also logs the
    agent's belief about the kitchen after each turn (belief.jsonl) for run_viewer.py's map."""
    from chefbot.agents.session import Session
    from chefbot.scripts.envs import ENVS

    agent_def = agents.load(agent)
    harness = agent_def.harness
    run_session = Session.open(agent_def, env, interface)  # refused here, before the env is built
    config = config or agent_def.loop_config()
    real = {"skills": [s for s in run_session.skills if s.interface != "robot-api-v1"], **(env_options or {})} if env == "real" else {}
    world = ENVS[env](task_path, seed, noise, **real)
    from chefbot.agent.memory.lessons import kitchen_key
    from chefbot.agent.world.map import MemoryMismatch

    env_section = world.task.get(env) if isinstance(world.task.get(env), dict) else {}
    kitchen = kitchen_key(env, world.info.get("layout"), env_section.get("kitchen"))
    remembered, memory_note = memory is not None and Path(memory).exists(), None
    if remembered:  # the kitchen as the last run left it, not the env's map (MessyMem's persistent memory)
        try:  # its beliefs faded for the time since it was saved (memory_age_h: as if that many hours had passed)
            world.world_map = WorldMap.load(memory, kitchen, None if memory_age_h is None else memory_age_h * 3600)
        except MemoryMismatch as exc:  # another kitchen's memory: start from this kitchen's map, keep the file
            remembered, memory_note = False, str(exc)
            print(f"[run_agent] not loading {memory}: {exc}", file=sys.stderr, flush=True)
    # A long task can raise its own run limits: `limits: {max_turns: 250}` in the task file.
    limits = task_limits(config, world.task)
    if limits:
        import dataclasses

        config = dataclasses.replace(config, **limits)
    if world.task.get("steps"):
        plan = Plan.from_dict(world.task)
    elif plan_from == "prompt":  # a job with no hand-written plan: the planner writes the only one
        plan = Plan(world.task.get("goal") or "", [])
    else:
        raise SystemExit(f"{task_path} has no hand-written plan (no steps:): run it with --plan-from prompt")
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = out / f"{stamp}_{world.name}_{env}_s{seed}"
    inputs = _save_inputs(run_dir, task_path, memory, lessons)  # the job as it ran, the memory it started from
    llm = llm or OpenRouterClient(config.model, temperature=config.temperature, provider=config.provider)
    if judge is None and env == "real":
        judge = UncheckedJudge()  # no ground truth on the real robot: a completed step is taken as done
    from chefbot.agent.plan.conditions import GroundedChecker, Vocabulary

    # A grounded done_when (conditions.py) is decided by code; anything else by the LLM judge, as before
    judge = judge or GroundedChecker(StateChecker(
        OpenRouterClient(config.judge_model, provider=config.provider), config.judge_model, config.judge_temperature
    ))
    vocab = None  # the kitchen's own words and cook stages: the planner's done_when must use them (not on the real robot)
    if env != "real":
        from chefbot.environments.symbolic.world import Timing

        section = world.task.get(env) if isinstance(world.task.get(env), dict) else {}
        vocab = Vocabulary.build(world.world_map, Timing.load(section.get("timing") or world.task.get("timing")))
    live_lessons = None
    if lessons is not None:  # lessons across runs: per (skill, object kind, place kind), notes, how runs went
        from chefbot.agent.memory.lessons import LiveLessons

        live_lessons = LiveLessons.open(lessons, world.name, kitchen)
    tools = world.task.get("tools") or {}  # a task can withhold tools: {exclude: [...], only: [...]}
    holder: dict = {}
    planning = None
    if plan_from == "prompt" and user is None and world.task.get("user"):  # the task's simulated user answers the planner
        from chefbot.agent.plan.simulated_user import SimulatedUser

        user = SimulatedUser(OpenRouterClient(config.judge_model, provider=config.provider), prompt or world.task.get("prompt"),
                             world.task["user"])  # fmt: skip
    if plan_from == "prompt":
        planning = Planning(prompt or world.task.get("prompt"), planner_llm or OpenRouterClient(config.model, temperature=config.temperature,
                            provider=config.provider), agent_def.prompts_dir / "planner.md", user, holder, run_dir, narrate, vocab,
                            extra=planner_sections(agent_def.prompts_dir, run_session))  # fmt: skip
        operator = planning.operator
    try:
        skill_tools = []  # chefbot-v1 skills: one sandboxed episode per call (runtime/agent_skills.py)
        if world.skills is not None:
            world.skills.move_to(run_dir / "skills")
            skill_tools = [world.skills.tool(s) for s in run_session.skills if s.sandboxed]
        if world.host_skills is not None:  # host-v1 skills: in this process, on the same host
            world.host_skills.move_to(run_dir / "skills")
            skill_tools += [world.host_skills.tool(s) for s in run_session.skills if s.interface == "host-v1"]
        held = {}  # the session, once built: TASK STATE's "holding" follows the real gripper after each skill
        if world.gripper_holds is not None:
            skill_tools = [(schema, _tracking_held(handler, world.gripper_holds, held)) for schema, handler in skill_tools]
        session = harness.AgentSession.build(
            plan, world.robot, world.detector, world.world_map, world.clock, run_dir, judge, world.observer,
            config, agent_def.settings, operator=operator,
            tools_exclude=tuple(tools.get("exclude") or ()), tools_only=tuple(tools["only"]) if tools.get("only") else None,
            prompts_dir=agent_def.prompts_dir, agent_tools=run_session.tools,
            robot_skills=[s for s in run_session.skills if s.interface == "robot-api-v1"], skill_tools=skill_tools,
            reload=(lambda: None) if planning is not None else None, narrate=narrate, lessons=live_lessons,
        )  # fmt: skip
        holder["session"] = session
        if planning is not None:
            plan = planning.first_plan(session) or plan
    except BaseException:
        world.close()  # the real robot: let go of it
        raise
    held["nav"] = session.registry.tools
    session.bus.add_safety(world.safety)
    if env != "real" and world.observer is not None:  # each step's deadline, checked by code on every poll
        from chefbot.agent.plan.conditions import DeadlineWatch

        session.bus.add_safety(DeadlineWatch(lambda: session.store.live, world.observer.observe))
    session.log.start(
        task=world.name, task_file=str(task_path), seed=seed, library=library.selected(), agent={"name": agent_def.name, "harness": agent_def.harness_name},
        session=run_session.describe(), memory={"path": str(memory) if memory else None, "loaded": remembered, "kitchen": kitchen,
                                                           "age_h": memory_age_h, "not_loaded": memory_note},
        lessons={"path": str(lessons), "kitchen": live_lessons.run.kitchen, "keys": len(live_lessons.store.stats),
                 "runs": len(live_lessons.store.runs)} if live_lessons is not None else None,
        reference_plan=plan.to_dict(), models={"agent": config.model, "judge": config.judge_model},
        tools=[s["function"]["name"] for s in session.registry.schemas],
        config=config.__dict__, git_commit=git_commit(REPO), **inputs, **world.info,
    )  # fmt: skip
    for t, what in world.applied:
        session.log.record("disturbance", 0, at=t, what=what)
    logged = len(world.applied)

    recorder = None
    if video is None:
        video = env == "robocasa" and world.stack is not None
    if video:
        if world.stack is None:
            raise SystemExit("--video needs --env robocasa")
        from chefbot.scripts.record_rollout import Recorder

        recorder = Recorder(world.stack, session.registry, world.world_map, run_dir / "video.mp4", video_speed)
        recorder.caption = (f"{world.name}: {plan.goal}", "")
        recorder.hold(2.0)

    belief_log = run_dir / "belief.jsonl"

    def log_belief(s) -> None:
        """The agent's own picture of the kitchen after this turn (never the truth): run_viewer.py draws it."""
        try:
            with belief_log.open("a") as f:
                f.write(json.dumps(belief_snapshot(s, world.world_map), default=str) + "\n")
        except Exception as exc:  # a log, never a reason to stop the run
            if not quiet:
                print(f"         (belief log: {type(exc).__name__}: {exc})", flush=True)

    log_belief(session)

    def before_turn(s) -> None:
        nonlocal logged
        world.on_plan({step.id: step.status for step in s.store.live.steps})
        for t, what in world.applied[logged:]:
            s.log.record("disturbance", s.turn, at=t, what=what)
            if not quiet:
                print(f"         !! disturbance at {t:.0f}s: {what}", flush=True)
        logged = len(world.applied)

    def call_text(tool: str, args: dict) -> str:
        return f"{tool}({', '.join(f'{k}={json.dumps(v)}' for k, v in args.items())})"

    def before_action(s, tool: str, args: dict, reasoning) -> None:
        if recorder is not None:
            recorder.mark(s.turn)
            step = s.store.active()
            recorder.caption = (f"> {call_text(tool, args)}", (f"[{step.id}] " if step else "") + _short(reasoning or "", 120))

    def after_action(s, tool: str, args: dict, result, reasoning) -> None:
        world.on_tool(tool)
        log_belief(s)
        mark = "ok " if result.success else f"ERR {result.error}"
        if recorder is not None:
            took = result.data.get("took", "") if isinstance(result.data, dict) else ""
            recorder.caption = (f"> {call_text(tool, args)}", f"{mark.strip()}  {_short(result.message, 110)}"
                                + (f"   (took {took})" if took else ""))  # fmt: skip
            recorder.hold(2.0 if tool in ("wait", "complete") else 1.0)
        if quiet:
            return
        if reasoning:
            print(f"         {_short(reasoning)}", flush=True)
        print(f"{s.turn:>4} {s.clock.now():>6.0f}s  {call_text(tool, args):<48} {mark}  {_short(result.message, 70)}", flush=True)

    runner = harness.AgentRunner(session, llm, on_limit=world.on_limit, before_turn=before_turn, after_action=after_action,
                         before_action=before_action)  # fmt: skip
    outcome = ("crashed", "")
    try:
        outcome = runner.run()
        from chefbot.agent.logging.run_log import read_timeline

        called = [r["tool"] for r in read_timeline(run_dir) if r["kind"] == "action" and r["result"]["success"]]
        verdict = world.success(called, outcome=outcome[0]) if env == "symbolic" else world.success(called)
        if recorder is not None:
            recorder.caption = (f"{outcome[0]}: {_short(outcome[1], 100)}",
                                f"ground truth: {'SUCCESS' if verdict['success'] else 'FAILURE'}")  # fmt: skip
            recorder.hold(3.0)
    finally:
        if recorder is not None:
            recorder.close()
        world.close()
        if memory is not None:  # what this run learned about the kitchen, for the next one, with how sure of each
            if memory_note is None:  # never overwrite another kitchen's memory
                session.registry.tools.save_map(memory, kitchen)
        reflection = None
        if live_lessons is not None:  # what this run taught, for the next ones (its own outcome, never ground truth)
            if reflect:  # the reflection turn: the agent writes its own lessons with note_lesson (memory/reflect.py)
                from chefbot.agent.logging.run_log import read_timeline as _timeline
                from chefbot.agent.memory.reflect import reflect as _reflect

                actions = [r for r in _timeline(run_dir) if r["kind"] == "action"]
                reflection = _reflect(llm, live_lessons, prompt or world.task.get("prompt") or plan.goal, outcome[0], outcome[1],
                                      actions, run_dir=run_dir, turn=session.turn + 1, t=world.clock.now())  # fmt: skip
            live_lessons.close(outcome[0], outcome[1], session.turn)
    _save_outputs(run_dir, memory, lessons)  # the memory it left, for the trajectory's "memory in and out"
    end_path = run_dir / "end.json"
    end = json.loads(end_path.read_text())
    try:  # the verifier's score in the run folder (bench/metrics.py): success, partial credit, the rules that failed
        from chefbot.bench.metrics import rescore

        end["score"] = {k: v for k, v in rescore(run_dir).items() if k in ("success", "partial", "rules", "rules_ok", "missing")}
    except Exception as exc:  # noqa: BLE001 (a job without success rules, a symbolic-only job)
        end["score"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    end["ground_truth"] = verdict
    end["disturbances_applied"] = world.applied
    if reflection is not None:  # its cost counts in the run's totals
        end["reflection"] = {k: reflection[k] for k in ("notes", "refused", "error", "cost_usd")}
        totals = end.setdefault("totals", {})
        totals["cost_usd"] = round(float(totals.get("cost_usd") or 0) + reflection["cost_usd"], 6)
    end_path.write_text(json.dumps(end, default=str))
    start, end, timeline = load(run_dir)
    planner_log = load_planner(run_dir)
    (run_dir / "report.html").write_text(report_html(start, end, timeline, planner_log))
    (run_dir / "conversation.html").write_text(conversation_html(run_dir))
    from chefbot.scripts.run_view import build as build_view  # turn by turn: trajectory, kitchen state, plan, video

    build_view(run_dir)
    try:  # trace, belief-vs-truth map and video in sync (run_viewer.py): runs/<run>/viewer/index.html
        from chefbot.scripts.run_viewer import build_run

        build_run(run_dir, run_dir / "viewer", video_href="../video.mp4" if (run_dir / "video.mp4").exists() else None,
                  index_href=None)
    except Exception as exc:
        if not quiet:
            print(f"viewer page failed: {type(exc).__name__}: {exc}")
    text = (f"request: {planner_log['request']}\n" if planner_log else "") + summary(start, end, timeline)
    if not quiet:
        print("\n" + text)
        print(f"ground truth: {'not judged (no ground truth here)' if verdict['success'] is None else 'SUCCESS' if verdict['success'] else 'FAILURE'}"
              + (f" · missing {verdict['missing']}" if verdict["missing"] else "")
              + (f" · forbidden {verdict['forbidden_present']}" if verdict["forbidden_present"] else ""))  # fmt: skip
        print(f"conversation: {run_dir / 'conversation.html'}\nreport: {run_dir / 'report.html'}\nview: {run_dir / 'view.html'}" + (f"\nvideo: {run_dir / 'video.mp4'}" if recorder else ""))
    extra = {"plan_from": plan_from}
    if planning is not None:
        extra["planner"] = planning.summary()
    return {"run_dir": str(run_dir), "outcome": outcome[0], "summary_text": text, **verdict, "totals": end.get("totals", {}), **extra}


class Planning:
    """A run planned from a request: the planner writes the first plan and answers request_replan
    (agent/plan/planner.py). Its calls are logged to <run>/planner.json and its cost counts in the run's."""

    EXECUTOR_ONLY = {"complete", "set_status", "add_step", "skip_step", "request_replan", "finish", "set_timer",
                     "cancel_timer", "watch", "wait", "get_status", "stop", "get_pose", "holding", "nearby"}  # fmt: skip

    def __init__(self, request: str | None, llm, prompt: Path, user, holder: dict, run_dir: Path, narrate: bool = False,
                 vocab=None, extra: str = ""):
        from chefbot.agent.plan.planner import Planner

        if not request:
            raise SystemExit("--plan-from prompt needs a request: --prompt, or `prompt:` in the task file")
        self.request, self.holder, self.run_dir = request, holder, run_dir
        text = prompt.read_text() + extra + ((prompt.parent / "planner_narrate.md").read_text() if narrate else "")
        self.planner = Planner(llm, text, user, vocab=vocab)  # vocab: done_when must be grounded (conditions.py)
        self.calls: list[dict] = []

    def _context(self):
        from chefbot.agent.plan.planner import skills_text

        s = self.holder["session"]
        return s, s.task_state.kitchen_text(), skills_text(s.registry.schemas, self.EXECUTOR_ONLY)

    def _lessons(self, s, kitchen: str, more: str = "") -> str:
        """What past runs taught about the request's things and the kitchen's (run_agent --lessons; empty: none)."""
        lessons = s.task_state.lessons
        return lessons.planner_text(f"{self.request} {kitchen} {more}") if lessons is not None else ""

    def _log(self, kind: str, result, reason: str | None = None) -> None:
        s = self.holder["session"]
        s.totals.cost_usd += result.cost_usd
        entry = {"kind": kind, "reason": reason, "turn": s.turn, **result.to_dict(), "transcript": result.transcript,
                 "messages": result.messages}
        self.calls.append(entry)
        (self.run_dir / "planner.json").write_text(json.dumps({"request": self.request, "calls": self.calls}, indent=1, default=str))
        s.log.record("planner", s.turn, call=kind, accepted=result.plan is not None, refused=result.refused,
                     questions=result.questions, rejected=len(result.rejected), cost_usd=round(result.cost_usd, 5))  # fmt: skip

    def first_plan(self, session) -> Plan | None:
        s, kitchen, skills = self._context()
        result = self.planner.plan(self.request, kitchen, skills, self._lessons(s, kitchen))
        self._log("plan", result)
        if result.plan is None:
            s.plan_tools.outcome = ("refused", f"the planner can't plan it: {result.refused}")
            return None
        s.store.replace(result.plan, "planned from the request", reference=True)
        return result.plan

    def operator(self, reason: str) -> str:
        """request_replan's answer: the planner's new plan ("reload"), or it says the request can't be done ("abort")."""
        s, kitchen, skills = self._context()
        result = self.planner.replan(self.request, reason, s.store.live, kitchen, skills, self._lessons(s, kitchen, reason))
        self._log("replan", result, reason)
        if result.plan is None:
            return "abort"
        s.store.replace(result.plan, f"replanned: {reason}")
        return "reload"

    def summary(self) -> dict:
        return {"calls": len(self.calls), "questions": sum(len(c["questions"]) for c in self.calls),
                "rejected": sum(len(c["rejected"]) for c in self.calls), "refused": next((c["refused"] for c in self.calls if c["refused"]), None),
                "cost_usd": round(sum(c["cost_usd"] for c in self.calls), 5)}  # fmt: skip


def _nobody(question: str) -> str:
    return ""  # the planner is then told nobody can answer


def _ask_in_terminal(question: str) -> str:
    return input(f"\nThe planner asks: {question}\n> ").strip()


def _tracking_held(handler, holds, held: dict):
    """A skill's handler that, after the skill, sets what the agent's TASK STATE says is held from the gripper itself
    (`holds()`): on the real robot the pick and the place are episodes the in-process tools never see, so "holding"
    would stay "nothing". Held: the object the last skill named that left the fingers closed on something."""
    import functools

    @functools.wraps(handler)
    def call(**args):
        result = handler(**args)
        nav = held.get("nav")
        if nav is not None:
            try:
                now = holds()
            except Exception:  # noqa: BLE001  (the state stalled: leave it as it was)
                return result
            if not now:
                nav.held = None
            elif nav.held is None:
                nav.held = {"id": str(args.get("object") or "something")}
        return result

    return call

def _save_inputs(run_dir: Path, task_path: Path, memory: Path | None, lessons: Path | None) -> dict:
    """What the run starts from, kept in its folder (Harbor keeps the task and its checksum): job.yaml (the job as it
    ran), memory_in.yaml and lessons_in.json (if they exist). Returns start.json's fields for them: the job's sha256,
    the command line, the versions of what ran it."""
    import hashlib
    import platform
    import shutil
    from importlib import metadata

    run_dir.mkdir(parents=True, exist_ok=True)
    data = Path(task_path).read_bytes()
    (run_dir / "job.yaml").write_bytes(data)
    for src, name in ((memory, "memory_in.yaml"), (lessons, "lessons_in.json")):
        if src is not None and Path(src).exists():
            shutil.copy(src, run_dir / name)
    versions = {"python": platform.python_version()}
    for pkg in ("robosuite", "robocasa", "mujoco"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return {"task_sha256": hashlib.sha256(data).hexdigest(), "command": [Path(sys.executable).name, *sys.argv],
            "cwd": str(Path.cwd()), "versions": versions}  # fmt: skip


def _save_outputs(run_dir: Path, memory: Path | None, lessons: Path | None) -> None:
    import shutil

    for src, name in ((memory, "memory_out.yaml"), (lessons, "lessons_out.json")):
        if src is not None and Path(src).exists():
            shutil.copy(src, run_dir / name)


def task_limits(config, task: dict) -> dict:
    """The task file's `limits:` that apply. It can raise turn and time limits for a long task, but the LLM spend cap
    the caller set (--max-cost: the cap the person reviewed in the UI) is a ceiling a job file can only lower (8 Dec:
    a job's max_llm_cost_usd 5.0 replaced the UI's 2.0 and the run spent $2.50)."""
    out = {k: v for k, v in (task.get("limits") or {}).items() if hasattr(config, k)}
    if "max_llm_cost_usd" in out:
        out["max_llm_cost_usd"] = min(float(out["max_llm_cost_usd"]), float(config.max_llm_cost_usd))
    return out


def _job_library(argv: list[str]) -> tuple[str | None, str | None]:
    """The library the --task file asks for (its top-level `library:`), and the task path; (None, path) if it names none."""
    task = next((argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--task"), None)
    task = task or next((a.split("=", 1)[1] for a in argv if a.startswith("--task=")), None)
    if task is None or not Path(task).exists():
        return None, task
    try:
        data = yaml.safe_load(Path(task).read_text()) or {}
    except yaml.YAMLError:
        return None, task
    return (data.get("library") if isinstance(data, dict) else None), task


def _use_the_jobs_library(argv: list[str]) -> None:
    """A job can name the library it needs (`library: chefbot`: its foods' models, cook stages, lids). The library is
    chosen once per process before the kitchen modules load (library.py), so a run started with another one is
    restarted with the job's. An explicit, different --library is refused rather than silently overridden."""
    wanted, task = _job_library(argv)
    if not wanted or wanted == library.selected():
        return
    asked = library._from_argv(argv)
    if asked is not None:
        raise SystemExit(f"{task} needs the {wanted} library (library: {wanted} in the job); this run asked for --library {asked}")
    print(f"[run_agent] {task} needs the {wanted} library: restarting with it", file=sys.stderr, flush=True)
    os.environ[library.ENV] = wanted
    os.execv(sys.executable, [sys.executable, "-m", "chefbot.scripts.run_agent", *argv])


def main() -> int:
    _use_the_jobs_library(sys.argv[1:])
    parser = argparse.ArgumentParser(description="Run the ChefBot agent on a task.")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--agent", choices=agents.names(), default=agents.DEFAULT, help="the agent (chefbot/agents/<name>)")
    parser.add_argument("--env", choices=["symbolic", "robocasa", "real"], default="symbolic",
                        help="real: the real robot through the onboard server (ssh -L 8765:localhost:8765 tidybot01)")
    parser.add_argument("--dry-run", action="store_true", help="real: send nothing to the arm or the gripper")
    parser.add_argument("--confirm", action="store_true", help="real: Enter before each move")
    parser.add_argument("--url", help="real: the onboard server (default: environments/real/config.yaml)")
    parser.add_argument("--speed", default="slow", help="real: speed profile for the arm and the base (default slow; one over the base cap is refused)")
    parser.add_argument("--arm-speed", default=None, help="real: the arm's speed profile (default --speed)")
    parser.add_argument("--base-speed", default=None, help="real: the base's speed profile (default --speed)")
    parser.add_argument("--objects", type=Path, default=None,
                        help="real: the kitchen's object map to start from (a real_kitchen explore run's objects_memory.json)")
    parser.add_argument("--plan-from", choices=["job", "prompt"], default="job",
                        help="job: the task file's plan; prompt: the planner plans from the request (--prompt or the task's prompt:)")
    parser.add_argument("--prompt", help="the user's request (with --plan-from prompt)")
    parser.add_argument("--narrate", action="store_true", help="the planner and the executor say what they do and why before each call")
    parser.add_argument("--memory", type=Path, help="the kitchen memory: loaded at the start if it exists, saved at the end")
    parser.add_argument("--memory-age", type=float, dest="memory_age_h",
                        help="with --memory: hours since it was saved, for its beliefs to fade (default: the real time since)")
    parser.add_argument("--lessons", type=Path,
                        help="the lessons file (JSON): what past runs taught, per skill and kind of object and place;"
                             " loaded at the start if it exists, this run merged in at the end (one file per env)")
    parser.add_argument("--no-reflect", action="store_true",
                        help="with --lessons: skip the reflection turn at the end (the agent writing its own lessons)")
    parser.add_argument("--no-user", action="store_true", help="nobody answers the planner's questions (an ablation)")
    parser.add_argument("--kitchen-view", choices=["relevant", "full"],
                        help="the executor's KITCHEN block: what the current steps need (relevant) or every object (full)")
    parser.add_argument("--window", type=int, help="calls kept verbatim in the executor's context (the agent's loop.window_n)")
    parser.add_argument("--interface", choices=INTERFACES, help="the robot API of the session (default: the agent's first)")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=None,
                        help="record the run: runs/<run>/video.mp4 (default: on in robocasa; --no-video to skip it)")
    parser.add_argument("--video-speed", type=int, default=2, help="record every Nth control tick (2: half the frames)")
    parser.add_argument("--seed", type=int, default=0)
    library.add_argument(parser)
    parser.add_argument("--out", type=Path, default=REPO / "runs")
    parser.add_argument("--model")
    parser.add_argument("--judge-model")
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--max-cost", type=float, dest="max_llm_cost_usd")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--noise", choices=["off", "task", "on"], default="task",
                        help="random failures: off (clean run), task (the task file's rates), on (noise.yaml under them)")  # fmt: skip
    parser.add_argument("--operator", choices=["terminal", "continue", "abort"], default="terminal",
                        help="answer to request_replan (non-interactive runs: continue or abort)")  # fmt: skip
    args = parser.parse_args()
    config = agents.load(args.agent).loop_config(model=args.model, judge_model=args.judge_model, max_turns=args.max_turns, window_n=args.window,
                                                 kitchen_view=args.kitchen_view,
                                                 max_llm_cost_usd=args.max_llm_cost_usd)  # fmt: skip
    operator = terminal_operator if args.operator == "terminal" else (lambda reason, a=args.operator: a)
    result = run(args.task, args.seed, args.out, config, operator=operator, quiet=args.quiet, noise=args.noise,
                 env=args.env, video=args.video, video_speed=args.video_speed, agent=args.agent, interface=args.interface,
                 env_options={"dry_run": args.dry_run, "confirm": args.confirm, "url": args.url, "speed": args.speed,
                              "arm_speed": args.arm_speed, "base_speed": args.base_speed, "objects": args.objects},
                 plan_from=args.plan_from, prompt=args.prompt, memory=args.memory, memory_age_h=args.memory_age_h, lessons=args.lessons, reflect=not args.no_reflect, narrate=args.narrate, user=_nobody if args.no_user else (None if args.quiet or not sys.stdin.isatty() else _ask_in_terminal))  # fmt: skip
    if args.quiet:
        print(json.dumps({k: v for k, v in result.items() if k != "summary_text"}, default=str))
    if result["success"] is None:  # not judged (the real robot): the agent's own word
        return 0 if result["outcome"] == "finished" else 1
    return 0 if result["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
