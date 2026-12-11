"""Run a job through run_agent's own harness and logging with a scripted policy in place of the LLM: a free run that
leaves the same run folder (start.json, run.jsonl, end.json, report.html, video.mp4 with --video) for the viewers.

    CHEFBOT_LIBRARY=chefbot python -m chefbot.scripts.scripted_run covered_egg --env robocasa --video --out runs/scripted

No LLM, no planner, no judge model: the policy reacts to each tool result (SCRIPTS below), and a step's done_when is
checked against ground truth by regexes over the kitchen's relation lines (TRUTH below), as the tests do.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from chefbot import library
from chefbot.agent.check.checker import CheckResult
from chefbot.agent.loop.llm import LLMResponse, ToolCall

REPO = Path(__file__).resolve().parents[2]


def covered_egg(env: str):
    """chefbot/jobs/covered_egg.yaml. The egg goes in on the counter (the arm cannot reach into a pan on the stove),
    then the pan, egg and all, onto a front burner; the lid, the burner, check_doneness until set, lid off, off."""
    burner = "burner_3" if env == "robocasa" else "burner_1"  # layout 2's front burner; the symbolic kitchen's

    def fetch(thing, to, to_label):
        yield "go_to", {"place": thing}
        yield "detect", {"classes": [thing]}
        yield "align", {"id": thing}
        yield "pick_up", {"id": thing}
        yield "go_to", {"place": to}
        yield "detect", {"classes": [to_label]}
        yield "align", {"id": to}  # may be unreachable on the stovetop: place from where go_to stood
        yield "place", {"id": to}

    lid = "saucepan lid" if env == "robocasa" else "saucepan_lid"
    yield from fetch("egg", "saucepan", "saucepan")
    yield "complete", {"step_id": "s1"}
    yield from fetch("saucepan", burner, "burner")
    yield "complete", {"step_id": "s2"}
    yield "go_to", {"place": lid}
    yield "detect", {"classes": ["saucepan lid"]}
    yield "align", {"id": lid}
    yield "pick_up", {"id": lid}
    yield "go_to", {"place": "saucepan"}
    yield "detect", {"classes": ["saucepan", "burner"]}
    yield "align", {"id": "saucepan"}  # unreachable in RoboCasa's stovetop: cover from where go_to stood
    yield "cover", {"id": "saucepan"}
    yield "complete", {"step_id": "s3"}
    yield "align", {"id": burner}
    yield "turn_on", {"id": burner}
    for _ in range(40):
        if "egg: set" in (yield "check_doneness", {"id": "saucepan"}):
            break
        yield "wait", {"timeout_s": 10}
    yield "complete", {"step_id": "s4"}
    yield "align", {"id": "saucepan"}
    yield "uncover", {"id": "saucepan"}
    yield "complete", {"step_id": "s5"}
    yield "align", {"id": burner}
    yield "turn_off", {"id": burner}
    yield "complete", {"step_id": "s6"}
    yield "finish", {"summary": "the egg cooked covered until set, the lid off and the burner off"}


SCRIPTS = {"covered_egg": covered_egg}
TRUTH = {  # step id -> regexes that must each match a ground-truth line for complete() to pass ("!": must not)
    "covered_egg": {
        "s1": [r"egg: inside saucepan"],
        "s2": [r"saucepan: on burner_\w+", r"egg: inside saucepan"],
        "s3": [r"saucepan: covered by saucepan_lid"],
        "s4": [r"egg: cook state = set"],
        "s5": [r"saucepan: uncovered"],
        "s6": [r"!burner_\w+: on"],  # "!": no line may match
    },
}


class ScriptedPolicy:
    """The LLM's place: each chat() answers with the script's next call; the script gets the last tool result."""

    def __init__(self, script):
        self._script, self._started = script, False

    def chat(self, messages, tools=None, **kwargs) -> LLMResponse:
        last = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "tool"), "")
        try:
            tool, args = self._script.send(last) if self._started else next(self._script)
        except StopIteration:
            tool, args = "finish", {"summary": "script ended", "abandon": True}
        self._started = True
        return LLMResponse(None, [ToolCall(f"call_{tool}", tool, json.dumps(args))])


class TruthJudge:
    """A step's done_when by ground-truth regexes, keyed by the step whose done_when it is."""

    def __init__(self, conditions: dict[str, list[str]]):
        self._conditions = conditions

    def check(self, condition: str, obs) -> CheckResult:
        lines = (obs.text or "").splitlines()
        patterns = self._conditions.get(condition, [])
        if not patterns:
            return CheckResult(False, "no ground-truth rule for this condition")
        missing = [p for p in patterns if not p.startswith("!") and not any(re.search(p, line) for line in lines)]
        missing += [p for p in patterns if p.startswith("!") and any(re.search(p[1:], line) for line in lines)]
        return CheckResult(not missing, "ok" if not missing else f"missing {missing}")


def main() -> int:
    from chefbot.scripts import run_agent

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job", choices=sorted(SCRIPTS))
    parser.add_argument("--env", choices=["symbolic", "robocasa"], default="robocasa")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "scripted")
    library.add_argument(parser)
    args = parser.parse_args()
    task = REPO / "chefbot" / "jobs" / f"{args.job}.yaml"
    import yaml

    steps = {s["id"]: s["done_when"] for s in yaml.safe_load(task.read_text())["steps"]}
    judge = TruthJudge({steps[k]: v for k, v in TRUTH[args.job].items()})
    result = run_agent.run(task, seed=args.seed, out=args.out, llm=ScriptedPolicy(SCRIPTS[args.job](args.env)), judge=judge,
                           operator=lambda reason: "abort", env=args.env, video=args.video)  # fmt: skip
    print(json.dumps({k: result[k] for k in ("run_dir", "outcome", "success", "missing", "forbidden_present")}, indent=1))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
