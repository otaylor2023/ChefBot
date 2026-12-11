"""A scripted learning curve for lessons across runs (agent/memory/lessons.py), free: no LLM.

The lessons_egg_1..3 episodes (chefbot/jobs) run in order in the symbolic kitchen through run_agent, the whole
harness (TASK STATE, tools, the lessons file), with a scripted policy in the LLM's place. The arm never sets an egg
into a pan there (the job's `affordances:`, after RoboCasa's "place egg in pan: failed 30/33, timeout"); the way that
works is the egg into the bowl, the bowl poured into the pan.

The policy only knows that way from TASK STATE's LESSONS section: without it, it tries place(pan) and retries
`--retries` times (the LLM agent in RoboCasa retried 9 times; 5 identical errors in a row end a run), then finds the
bowl route. With it, a lesson that "place egg in pan" keeps failing sends it to the bowl route at once. So the curve
shows what the mechanism can do (record, persist, digest, act), not what the LLM does with it: for that, the paid
benchmark (EVALUATION.md, "Lessons across runs").

    python -m chefbot.scripts.lessons_curve [--retries 1 4] [--out runs/lessons_curve]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from chefbot.agent.loop.llm import LLMResponse, ToolCall
from chefbot.scripts import run_agent

REPO = Path(__file__).resolve().parents[2]
EPISODES = ("lessons_egg_1", "lessons_egg_2", "lessons_egg_3")
_FAILING = re.compile(r"place egg in pan[\w ]*: failed (\d+)/(\d+)")


class ScriptedAgent:
    """An LLM stand-in: a generator of tool calls that gets each call's result and sees the latest TASK STATE."""

    def __init__(self, policy, **kw):
        self.policy, self.kw = policy, kw
        self.state, self.gen, self.n = "", None, 0

    def chat(self, messages, tools=None, **kw):
        last = messages[-1]["content"]
        self.state = last if isinstance(last, str) else "".join(x.get("text", "") for x in last)
        result = next((json.loads(m["content"]) for m in reversed(messages) if m.get("role") == "tool"), None)
        try:
            if self.gen is None:
                self.gen = self.policy(self, **self.kw)
                name, args = next(self.gen)
            else:
                name, args = self.gen.send(result)
        except StopIteration:
            name, args = "finish", {"summary": "nothing left to try", "abandon": True}
        self.n += 1
        return LLMResponse(None, [ToolCall(f"c{self.n}", name, json.dumps(args))])

    def knows_the_pan_fails(self) -> bool:
        """LESSONS says placing an egg in a pan fails at least half the time."""
        section = self.state.split("LESSONS FROM PAST RUNS", 1)[-1].split("\n\n", 1)[0] if "LESSONS FROM PAST RUNS" in self.state else ""
        m = _FAILING.search(section)
        return bool(m) and int(m.group(1)) * 2 >= int(m.group(2))


# -- the policy -------------------------------------------------------------------------------------------------


def _at(place: str, target: str):
    yield "go_to", {"place": place}
    yield "detect", {}
    return (yield "align", {"id": target})


def _fetch(obj: str, place: str):
    yield from _at(place, obj)
    return (yield "pick_up", {"id": obj})


def _into_pan(agent, egg: str, pan_place: str, bowl_place: str, retries: int):
    """The held egg into the pan: placed (unless a lesson says it fails), else by the bowl."""
    if not agent.knows_the_pan_fails():
        yield from _at(pan_place, "pan")
        for _ in range(1 + retries):
            r = yield "place", {"id": "pan"}
            if r["success"]:
                return True
    yield from _at(bowl_place, "bowl")
    yield "place", {"id": "bowl"}
    yield "pick_up", {"id": "bowl"}
    yield from _at(pan_place, "pan")
    r = yield "pour", {"id": "pan"}
    yield from _at(bowl_place, bowl_place)  # the bowl back where it was
    yield "place", {"id": bowl_place}
    return r["success"]


def policy(agent, episode: str, retries: int):
    if episode == "lessons_egg_1":
        yield from _fetch("egg", "counter_1")
        yield from _into_pan(agent, "egg", "counter_2", "counter_1", retries)
        yield "complete", {"step_id": "s1"}
    elif episode == "lessons_egg_2":
        yield from _at("fridge", "fridge")
        yield "open", {"id": "fridge"}
        yield "detect", {"classes": ["egg"]}
        yield "align", {"id": "egg"}
        yield "pick_up", {"id": "egg"}
        yield "close", {"id": "fridge"}
        yield from _into_pan(agent, "egg", "stove", "counter_2", retries)
        yield "complete", {"step_id": "s1"}
        yield from _at("stove", "burner_1")
        yield "turn_on", {"id": "burner_1"}
        yield "set_timer", {"name": "egg", "seconds": 200, "step_id": "s2"}
        yield "wait", {"timeout_s": 240}
        yield "complete", {"step_id": "s2"}
        yield "turn_off", {"id": "burner_1"}
        yield "complete", {"step_id": "s3"}
    else:
        for egg in ("egg", "egg_2"):
            yield from _fetch(egg, "counter_2")
            yield from _into_pan(agent, egg, "counter_1", "table", retries)
        yield "complete", {"step_id": "s1"}
    yield "finish", {"summary": "done"}


# -- the curve --------------------------------------------------------------------------------------------------


def run_curve(out: Path, retries: int, lessons: bool, quiet: bool = True) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "lessons.json" if lessons else None
    if path is not None and path.exists():
        path.unlink()
    rows = []
    for k, episode in enumerate(EPISODES, 1):
        agent = ScriptedAgent(policy, episode=episode, retries=retries)
        r = run_agent.run(REPO / f"chefbot/jobs/{episode}.yaml", 0, out, llm=agent, operator=lambda reason: "abort",
                          quiet=quiet, env="symbolic", noise="off", lessons=path, reflect=False)  # fmt: skip
        actions = [json.loads(line) for line in (Path(r["run_dir"]) / "run.jsonl").read_text().splitlines()]
        actions = [a for a in actions if a["kind"] == "action"]
        failed = sum(not a["result"]["success"] for a in actions)
        rows.append({"episode": k, "task": episode, "lessons": lessons, "retries": retries, "success": bool(r["success"]),
                     "outcome": r["outcome"], "calls": len(actions), "failed_calls": failed, "run_dir": r["run_dir"]})  # fmt: skip
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retries", type=int, nargs="+", default=[1, 4], help="place retries before trying another way")
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "lessons_curve")
    a = ap.parse_args()
    rows = []
    for retries in a.retries:
        for lessons in (False, True):
            rows += run_curve(a.out / f"r{retries}_{'lessons' if lessons else 'none'}", retries, lessons)
    print(f"{'retries':>7} {'memory':>8}  " + "  ".join(f"ep{k}: ok calls failed" for k in (1, 2, 3)))
    for retries in a.retries:
        for lessons in (False, True):
            cells = [r for r in rows if r["retries"] == retries and r["lessons"] == lessons]
            print(f"{retries:>7} {'lessons' if lessons else 'none':>8}  " + "  ".join(
                f"ep{r['episode']}: {'Y' if r['success'] else 'N'} {r['calls']:>3} {r['failed_calls']:>3}   " for r in cells))  # fmt: skip
    (a.out / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"\nruns and results.json in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
