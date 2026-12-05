"""Free showcase of the map belief (no LLM): one scripted policy run through run_agent, on whatever chefbot is on
PYTHONPATH (this branch, or the code before it, extracted from git), so the same run can be compared old vs new.

    PYTHONPATH=<tree> python -m chefbot.scripts.belief_showcase --scenario fridge --env robocasa --out <dir> --video
    PYTHONPATH=<tree> python -m chefbot.scripts.belief_showcase --scenario distractors --env symbolic --out <dir>

fridge        the tomato is in the closed fridge; the robot looks for it twice from in front of the closed door, then
              opens the fridge, finds it, picks it up and closes the fridge (jobs: showcase tomato_egg_fridge.yaml)
distractors   the stir-fry plan with 30 distractor objects on the map: a few looks around (KITCHEN size)

The policy reads the last tool result for the ids it needs (a handle, the tomato). The run dir gets belief.jsonl,
the agent's belief after every turn in the trace viewer's shape: the new code's own record (run.jsonl `belief`),
or for the old code its map with confidence 1, or 0 for what it has given up on (its missing()).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chefbot.agent.check.checker import CheckResult
from chefbot.agent.harnesses.plan_loop import runner as runner_mod
from chefbot.agent.loop.llm import LLMResponse, ToolCall
from chefbot.scripts import run_agent

JOBS = Path(__file__).resolve().parents[3] / "showcase" / "map-belief" / "jobs"

FRIDGE = [
    ("go_to", {"place": "fridge"}),
    ("detect", {"classes": ["tomato"]}),  # the door is closed: nothing
    ("detect", {"classes": ["tomato"]}),  # again: the old rule gives the tomato up here
    ("detect", {"classes": ["fridge handle"]}),
    ("align", {"id": "<fridge handle>"}),
    ("open", {"id": "<fridge handle>"}),
    ("detect", {"classes": ["tomato"]}),
    ("align", {"id": "<tomato>"}),
    ("pick_up", {"id": "<tomato>"}),
    ("detect", {"classes": ["fridge handle"]}),
    ("align", {"id": "<fridge handle>"}),
    ("close", {"id": "<fridge handle>"}),
    ("finish", {"summary": "scripted showcase: the tomato is out of the fridge, the fridge closed", "abandon": True}),
]
DISTRACTORS = [
    ("go_to", {"place": "counter_1"}),
    ("detect", {}),
    ("go_to", {"place": "counter_2"}),
    ("detect", {}),
    ("go_to", {"place": "table"}),
    ("detect", {}),
    ("finish", {"summary": "scripted showcase: looked around", "abandon": True}),
]
SCENARIOS = {"fridge": ("tomato_egg_fridge.yaml", FRIDGE), "distractors": ("stir_fry_30_distractors.yaml", DISTRACTORS)}


class ScriptedPolicy:
    """Replies with the script's calls in order; "<label>" args become the id of the last detection with that label."""

    def __init__(self, script):
        self.script, self.i, self.ids = list(script), 0, {}

    def chat(self, messages, tools=None, **kw):
        for m in reversed(messages):
            if m.get("role") == "tool":
                data = (json.loads(m["content"]) or {}).get("data") or {}
                for d in data.get("detections") or []:
                    self.ids[d["label"]] = d["id"]
                break
        name, args = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        args = {k: (self.ids.get(v[1:-1], v[1:-1]) if isinstance(v, str) and v.startswith("<") else v) for k, v in args.items()}
        return LLMResponse(None, [ToolCall(f"c{self.i}", name, json.dumps(args))])


class NoJudge:
    def check(self, condition, observation):
        return CheckResult(False, "scripted showcase: not judged")


def _old_belief(session) -> dict:
    """The code before the map belief: its map, and 0 confidence for what missing() has given up on."""
    nav = session.registry.tools
    gone = nav.missing()
    objects = {e.name: {"in": e.inside, "confidence": 0.0 if e.name in gone else 1.0,
                        "band": "lost" if e.name in gone else "sure", "misses": nav.not_found.get(e.name, 0),
                        "xy": [round(v, 3) for v in e.location]}
               for e in nav._map.list() if e.kind == "object"}  # fmt: skip
    return {"turn": session.turn, "t": round(session.clock.now(), 1), "map": {"objects": objects},
            "where": {o: {"value": f.value, "source": f.source, "t": round(f.t, 1)} for o, f in nav.kitchen.where.items()},
            "states": {n: {"value": f.value, "source": f.source, "t": round(f.t, 1)} for n, f in nav.kitchen.states.items()},
            "held": nav.held["id"] if nav.held else None, "missing": sorted(gone)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--env", choices=["symbolic", "robocasa"], default="symbolic")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--jobs", type=Path, default=JOBS)
    args = parser.parse_args()
    job, script = SCENARIOS[args.scenario]
    new_code = hasattr(runner_mod.AgentRunner, "_log_belief")
    beliefs: list[dict] = []
    turn = runner_mod.AgentRunner._turn

    def _turn(self):  # the belief after each turn, for the old code (the new logs its own)
        if not beliefs:
            beliefs.append(_old_belief(self.s) | {"turn": 0})
        turn(self)
        beliefs.append(_old_belief(self.s))

    if not new_code:
        runner_mod.AgentRunner._turn = _turn
    result = run_agent.run(args.jobs / job, 0, args.out, llm=ScriptedPolicy(script), judge=NoJudge(),
                           operator=lambda reason: "abort", quiet=True, noise="off", env=args.env, video=args.video)  # fmt: skip
    run_dir = Path(result["run_dir"])
    if new_code:
        beliefs = [r for r in map(json.loads, (run_dir / "run.jsonl").read_text().splitlines()) if r.get("kind") == "belief"]
    (run_dir / "belief.jsonl").write_text("".join(json.dumps(b, default=str) + "\n" for b in beliefs))
    print(json.dumps({"run_dir": str(run_dir), "code": "new" if new_code else "old", "turns": len(beliefs) - 1}))


if __name__ == "__main__":
    main()
