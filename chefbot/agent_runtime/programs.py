"""The programs an agent episode runs: skills and agents, each a folder.

    a skill    a folder with main.py (`run(robot, **args)`) and, optionally, skill.yaml. It speaks chefbot-v1
               (interface/skill_api.py: the robot's API, unchanged: a registered skill such as fr3_fridge1_v163 runs
               as a callee as it is). `kind: monitor` in skill.yaml makes it a monitor: it speaks agent-v1, may
               observe but never move, and sends events (robot.emit). `interface: tick-v1` makes it a stepping skill,
               loaded into the tick-v1 agent that pins it (robot.skill(name)), not run as its own process.
    an agent   a folder with agent.yaml and main.py; it speaks agent-v1 (interface/agent_api.py) or tick-v1
               (interface/tick_v1.py).

References. A program is named by its folder: relative to the episode's root (the bundle: "skills/open_fridge",
"agents/open_fridge"), relative to the calling program's own folder when it starts with "./" or "../", or absolute.
Its `ref` (in logs, `callable_by`, the run's files) is its path relative to the root when it is inside the root.

agent.yaml:

    name: open_fridge
    entry: main.py:run                 # default
    interface: agent-v1                # or tick-v1
    args: {target: {type: string, doc: ...}}
    returns: {ok: bool, reason: string}
    models: {gemini-2.5-flash: {runs: api}, owlv2: {runs: vision_models}, gpt-6-astra: {runs: codex_cli}}
    calls:                             # what it may call or monitor, by the name its code uses: robot.call("open")
      open: skills/open_fridge/fr3_fridge1_v163
      watch: ./monitors/door_watch     # a list instead: each reference is its own name
    callable_by: [agents/chef]         # who may call it (absent: anyone whose calls name it)
    budget: {wall_s: 120, model_usd: 0.2}   # at most this of its caller's (or the episode's)
    cameras: [wrist, pole]             # default: all
    arm_only: false

A skill's skill.yaml may say kind, interface, models, callable_by, budget, cameras and arm_only the same way. A skill
with no skill.yaml gets what the episode allows (`allow`: the lab's or the run's flags).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MAX_DEPTH = 4  # agents calling agents calling ...
SKILL_INTERFACES = ("chefbot-v1", "agent-v1", "tick-v1")
AGENT_INTERFACES = ("agent-v1", "tick-v1")


class ProgramError(ValueError):
    pass


def _path(ref: str, root: Path, base: Path | None) -> Path:
    if ref.startswith(("./", "../")):
        if base is None:
            raise ProgramError(f"{ref!r} is relative to a program's folder, but nothing called it")
        return (base / ref).resolve()
    p = Path(os.path.expanduser(ref))
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def canonical(d: Path, root: Path) -> str:
    """A program's ref: its folder relative to the root (inside it), else its absolute path."""
    d, root = Path(d).resolve(), Path(root).resolve()
    try:
        return str(d.relative_to(root))
    except ValueError:
        return str(d)


@dataclass
class Program:
    ref: str
    kind: str  # agent | action | monitor
    dir: Path
    manifest: dict = field(repr=False)
    has_manifest: bool = True
    root: Path = field(default=Path("."), repr=False)

    @property
    def interface(self) -> str:
        default = "agent-v1" if self.kind in ("agent", "monitor") else "chefbot-v1"
        return str(self.manifest.get("interface", default))

    @property
    def entry(self) -> str:
        return str(self.manifest.get("entry", "main.py:run"))

    @property
    def calls(self) -> dict[str, str]:
        """name -> the ref of what it calls (an agent's manifest's `calls`, resolved)."""
        if self.kind != "agent":
            return {}
        c = self.manifest.get("calls") or {}
        items = c.items() if isinstance(c, dict) else ((str(r), str(r)) for r in c)
        return {str(k): canonical(_path(str(v), self.root, self.dir), self.root) for k, v in items}

    def resolve(self, name: str) -> str:
        """The ref a call by `name` runs."""
        calls = self.calls
        if name not in calls:
            raise ProgramError(f"{self.ref} may not call {name!r}: its manifest's calls are {sorted(calls) or 'none'}")
        return calls[name]

    def tick_skills(self) -> dict[str, Path]:
        """name -> folder of each pinned tick-v1 skill (loaded into this agent's own process)."""
        out = {}
        for name, ref in self.calls.items():
            prog = load(ref, self.root)
            if prog.kind == "action" and prog.interface == "tick-v1":
                out[name] = prog.dir
        return out

    @property
    def callable_by(self) -> list[str] | None:
        c = self.manifest.get("callable_by")
        return None if c is None else [canonical(_path(str(x), self.root, self.dir), self.root) for x in c]

    @property
    def budget(self) -> dict:
        return dict(self.manifest.get("budget") or {})

    def access(self, allow: dict | None = None) -> dict:
        """What the runtime serves it: the models its manifest lists (all the episode allows, without a manifest),
        within what the episode allows; its cameras; whether it may move the robot."""
        allow = {"llm": True, "vision": True, "astra": True, **(allow or {})}
        if self.has_manifest and "models" in self.manifest or self.kind == "agent":
            models = self.manifest.get("models") or {}
            runs = {(m or {}).get("runs") for m in models.values()}
            llm, astra = "api" in runs, "codex_cli" in runs
            vision = sorted(n for n, m in models.items() if (m or {}).get("runs") == "vision_models")
        else:
            llm, astra, vision = True, True, True  # no manifest: what the episode allows
        if allow["vision"] is False:
            vision = []
        elif isinstance(allow["vision"], list):
            vision = [v for v in allow["vision"]] if vision is True else [v for v in vision if v in allow["vision"]]
        c = self.manifest.get("cameras", True)
        return {"llm": bool(llm and allow["llm"]), "vision": vision, "astra": bool(astra and allow["astra"]),
                "cameras": [str(n) for n in c] if isinstance(c, list) else bool(c), "arm_only": bool(self.manifest.get("arm_only", False)),
                "moves": self.kind != "monitor"}  # fmt: skip


def load(ref: str, root: Path, base: Path | None = None) -> Program:
    """The program `ref` names (relative to `root`, or to `base`, the calling program's folder, for ./ and ../)."""
    root = Path(root).resolve()
    d = _path(str(ref), root, base)
    if not d.is_dir():
        raise ProgramError(f"no program {ref!r} ({d} is not a folder)")
    agent_yaml, skill_yaml = d / "agent.yaml", d / "skill.yaml"
    has = agent_yaml.exists() or skill_yaml.exists()
    m = yaml.safe_load((agent_yaml if agent_yaml.exists() else skill_yaml).read_text()) or {} if has else {}
    if agent_yaml.exists():
        kind = "agent"
    else:
        kind = "monitor" if m.get("kind") == "monitor" else "action"
        if m.get("privileged"):
            raise ProgramError(f"{ref} is privileged (sim ground truth): it can't run inside an agent")
    p = Program(canonical(d, root), kind, d, m, has, root)
    if kind != "action" or p.interface != "tick-v1":
        if not (d / p.entry.split(":")[0]).exists():
            raise ProgramError(f"{p.ref}: no {p.entry.split(':')[0]}")
    if kind == "agent" and p.interface not in AGENT_INTERFACES:
        raise ProgramError(f"{p.ref}: an agent speaks {' or '.join(AGENT_INTERFACES)}, not {p.interface!r}")
    if kind == "monitor" and p.interface != "agent-v1":
        raise ProgramError(f"{p.ref}: a monitor speaks agent-v1 (it sends events), not {p.interface!r}")
    if kind == "action" and p.interface not in SKILL_INTERFACES:
        raise ProgramError(f"{p.ref}: interface {p.interface!r} is not one of {', '.join(SKILL_INTERFACES)}")
    return p


def check_call(caller: Program | None, callee: Program, stack: list[str]) -> None:
    """May `caller` (None: the episode itself) call `callee` now, with `stack` the refs already running above it?"""
    if caller is not None and callee.ref not in caller.calls.values():
        raise ProgramError(f"{caller.ref} may not call {callee.ref}: its manifest's calls are {sorted(caller.calls) or 'none'}")
    if caller is not None and callee.callable_by is not None and caller.ref not in callee.callable_by:
        raise ProgramError(f"{callee.ref} may be called only by {callee.callable_by}")
    if callee.ref in stack:
        raise ProgramError(f"{callee.ref} is already running above this call (no cycles)")
    if len(stack) >= MAX_DEPTH:
        raise ProgramError(f"calls nest at most {MAX_DEPTH} deep")
