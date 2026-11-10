"""The agent runtime's entry point (README.md).

    python -m <runtime> run --agent agents/open_fridge --host sim:worlds/s3 [--seed 0] [--sim real_odometry] [--video]
    python -m <runtime> run --bundle . --task open_fridge --host real:ws://ROBOT:8765 [--base odometry]
    python -m <runtime> check --agent agents/open_fridge [--root .]
    python -m <runtime> log runs/agent_.../robot_log.jsonl

<runtime> is this package's name where it is: chefbot.agent_runtime in ChefBot, agent_runtime in a bundle (run from
the bundle's folder). --host: sim:WORLD_DIR (a world folder: world.xml + annotations.yaml, on the MuJoCo trainsim,
which needs agentic-skills-exploration's sim/ on the PYTHONPATH) or real[:URL] (the robot's onboard server:
RealHost, the robot layer, real time; unattended: no confirmations). The robot never needs the simulator.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

from . import programs as P
from .episode import LIMITS, run_agent


def find_root(start: Path) -> Path:
    """The nearest folder at or above `start` with a bundle.yaml (the bundle), else the current folder."""
    for d in [start, *start.parents]:
        if (d / "bundle.yaml").exists():
            return d
    return Path.cwd().resolve()


def resolve(a) -> tuple[Path, str, dict | None]:
    """(root, the root program's ref, its args) from --bundle / --root / --agent / --task / --args."""
    root = Path(a.bundle or a.root or ".").resolve() if (a.bundle or a.root) else None
    args = None
    agent = a.agent
    if a.task:
        root = root or find_root(Path(agent).resolve() if agent else Path.cwd().resolve())
        tasks = (yaml.safe_load((root / "bundle.yaml").read_text()) or {}).get("tasks") or {} if (root / "bundle.yaml").exists() else {}
        if a.task not in tasks:
            raise SystemExit(f"no task {a.task!r} in {root / 'bundle.yaml'} (tasks: {sorted(tasks) or 'none'})")
        t = tasks[a.task] or {}
        agent = agent or t.get("run")
        args = dict(t.get("args") or {})
    if not agent:
        if root is not None and (root / "bundle.yaml").exists():
            agent = (yaml.safe_load((root / "bundle.yaml").read_text()) or {}).get("agent")
        if not agent:
            raise SystemExit("which program? --agent DIR, or --task NAME (a task in bundle.yaml), or a bundle.yaml `agent`")
    root = root or find_root(Path(agent).resolve())
    ref = P.canonical(Path(agent).resolve() if Path(agent).exists() else root / agent, root)
    if a.args:
        args = {**(args or {}), **json.loads(a.args)}
    return root, ref, args


def cmd_run(a) -> int:
    from chefbot import embodiments
    from chefbot.runtime import models as M

    from . import hosts

    root, ref, args = resolve(a)
    P.load(ref, root)  # fails here, before a host starts, if the program isn't one
    out = Path(a.out or Path("runs") / f"agent_{Path(ref).name}_{time.strftime('%m%d-%H%M%S')}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    robot = embodiments.load(a.robot)
    use_base = a.base != "hold" or a.host.startswith("sim")
    speed = robot.speed(a.speed, use_base=use_base)
    if a.base == "odometry":
        from chefbot.interface.limits import odometry_base_check

        odometry_base_check(speed.base_max_vel)
    host, task = hosts.make(a.host, robot, speed, out, sim=_sim(a.sim), robot_dir=a.robot_dir, record=a.video, base=a.base, ready=a.ready)
    from . import models as MM

    gemini = MM.from_env()  # a lab's model proxy, if it gave one; else the key here, if any
    llm = a.model_usd > 0 and (gemini is not None or M.gemini_key_present())
    ledger = M.Ledger(Path(a.ledger or out / "model_ledger.jsonl"), a.model_usd) if llm and gemini is None else None
    if not llm:
        gemini = None
    vision = M.Vision(a.vision_url) if a.vision_url else None
    limits = {**LIMITS, "wall_s": a.wall_s, "model_usd": a.model_usd}
    try:
        r = run_agent(host, task, ref, out, root=root, args=args, ledger=ledger, vision=vision, limits=limits,
                      allow={"astra": a.astra, "llm": llm}, gemini=gemini, record=a.video, seed=a.seed, tag=f"{Path(ref).name}_s{a.seed}",
                      item=a.host.partition(":")[2] or a.host)  # fmt: skip
    finally:
        host.close()
    keys = ("success", "checks", "end", "program_error", "returned", "robot_time_s", "wall_s", "max_lag_s", "model_usd", "programs", "links")
    print(json.dumps({k: r.get(k) for k in keys if k in r}, indent=1, default=str))
    print(f"episode folder: {out}")
    return 0


def cmd_check(a) -> int:
    root, ref, _ = resolve(a)
    problems, seen = [], set()

    def walk(prog: P.Program, depth: int) -> None:
        if prog.ref in seen:
            return
        seen.add(prog.ref)
        print(f"{'  ' * depth}{prog.ref}: {prog.kind}, {prog.interface}")
        for name, cref in prog.calls.items():
            try:
                callee = P.load(cref, root)
                P.check_call(prog, callee, [prog.ref])
                walk(callee, depth + 1)
            except P.ProgramError as e:
                problems.append(f"{prog.ref} calls {name}: {e}")

    try:
        walk(P.load(ref, root), 0)
    except P.ProgramError as e:
        problems.append(str(e))
    print("\n".join(f"- {p}" for p in problems) if problems else "ok")
    return 1 if problems else 0


def _sim(s):
    if s and "=" in s:
        out = {}
        for kv in s.split(","):
            k, v = kv.split("=", 1)
            try:
                out[k] = json.loads(v)
            except json.JSONDecodeError:
                out[k] = v
        return out
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agent_runtime", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        s = sub.add_parser(name)
        s.add_argument("--agent", help="the root program's folder (an agent, or a skill)")
        s.add_argument("--bundle", help="a bundle folder (bundle.yaml): the root that references are relative to")
        s.add_argument("--root", help="what references are relative to (default: the nearest bundle.yaml above the agent, else here)")
        s.add_argument("--task", help="a task in bundle.yaml's tasks: its program (`run`) and args")
        s.add_argument("--args", help="the root program's arguments, as JSON (merged over the task's)")
        if name == "run":
            s.add_argument("--host", required=True, help="sim:WORLD_DIR or real[:URL]")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--out", help="the episode folder (default runs/agent_<name>_<time>)")
            s.add_argument("--sim", default=os.environ.get("AGENT_SIM_OPTIONS", "real"), help="a simulator's options: a preset or preset=real,depth=exact")
            s.add_argument("--robot-dir", type=Path, help="a robot folder of your own (the simulated body)")
            s.add_argument("--robot", default="tidybot_fr3")
            s.add_argument("--speed", default=None, help="the speed profile (default the robot's)")
            s.add_argument("--base", default="odometry", choices=["hold", "mocap", "odometry"], help="a real host's base mode (default odometry)")
            s.add_argument("--ready", action="store_true", help="a real host: the arm to the ready position first")
            s.add_argument("--video", action="store_true", help="a simulator: render video.mp4 afterwards")
            s.add_argument("--wall-s", type=float, default=LIMITS["wall_s"], help="the episode's time")
            s.add_argument("--model-usd", type=float, default=0.0, help="the episode's Gemini dollars (needs GEMINI_API_KEY)")
            s.add_argument("--ledger", help="a shared model ledger (JSON lines)")
            s.add_argument("--vision-url", default=os.environ.get("VISION_URL"))
            s.add_argument("--astra", action="store_true", help="allow Astra (Codex CLI) calls")
    s = sub.add_parser("log")
    s.add_argument("path", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "check":
        return cmd_check(a)
    from .runlog import summary

    print(summary(a.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
