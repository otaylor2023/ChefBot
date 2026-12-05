"""A scripted stand-in for the LLM, run through the real harness (run_agent.run): a free benchmark run that leaves the
same run folder a paid one does (start.json, run.jsonl, end.json, view.html, video.mp4), scored by the job's own
success rules. No LLM, no judge (every `complete` is taken as done, as on the real robot's unchecked judge).

The policy reads only what the agent reads (the tool results in the conversation) and answers with one tool call per
turn, from a script for the job: today fried_sausage (pan to a burner, sausage in the pan, burner on, wait, burner
off, pour onto the plate), with retries where an agent would retry.

    python -m chefbot.bench.scripted_run --job fried_sausage --layout 5 --out showcase/bench/runs --video
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chefbot.agent.loop.llm import LLMResponse, ToolCall


def _pick(obj: str):
    for _ in range(3):
        yield "go_to", {"place": obj}
        yield "detect", {"classes": [obj]}
        yield "align", {"id": obj}
        r = yield "pick_up", {"id": obj}
        if r.get("success"):
            return True
    return False


def _put(target: str):
    for _ in range(3):
        yield "align", {"id": target}
        r = yield "place", {"id": target}
        if r.get("success"):
            return True
    return False


def fried_sausage():
    """The fried_sausage plan (s1..s5) as tool calls; each yield gets the tool's result (success, message, data)."""
    yield from _pick("pan")
    yield "go_to", {"place": "stove"}
    r = yield "detect", {"classes": ["burner"]}
    burners = [d["id"] for d in (r.get("data") or {}).get("detections", []) if d.get("label") == "burner"]
    burner = None
    for b in burners:
        yield "align", {"id": b}
        if (yield "place", {"id": b}).get("success"):
            burner = b
            break
    yield "complete", {"step_id": "s1"}
    yield from _pick("sausage")
    yield "go_to", {"place": "stove"}
    yield "detect", {"classes": ["pan"]}
    yield from _put("pan")
    yield "complete", {"step_id": "s2"}
    yield "align", {"id": burner or "burner"}
    yield "turn_on", {"id": burner or "burner"}
    yield "set_timer", {"name": "sausage", "seconds": 270, "step_id": "s3"}
    for _ in range(3):
        r = yield "wait", {"timeout_s": 120}
        if "timer" in (r.get("message") or "").lower():
            break
    yield "complete", {"step_id": "s3"}
    yield "turn_off", {"id": burner or "burner"}
    yield "complete", {"step_id": "s4"}
    yield from _pick("pan")
    yield "go_to", {"place": "plate"}
    yield "detect", {"classes": ["plate"]}
    yield "align", {"id": "plate"}
    yield "pour", {"id": "plate"}
    yield "complete", {"step_id": "s5"}
    yield "finish", {"summary": "scripted run: the sausage fried and poured onto the plate"}


SCRIPTS = {"fried_sausage": fried_sausage}


class ScriptedPolicy:
    """The LLM client's interface (chat -> LLMResponse) over a script generator. Costs nothing."""

    def __init__(self, script):
        self.gen = script()
        self.started = False
        self.n = 0

    def chat(self, messages, tools=None, **kwargs) -> LLMResponse:
        last = next((m for m in reversed(messages) if m.get("role") == "tool"), None)
        try:
            result = json.loads(last["content"]) if last and isinstance(last.get("content"), str) else {}
        except json.JSONDecodeError:
            result = {}
        try:
            tool, args = self.gen.send(result) if self.started else next(self.gen)
            self.started = True
        except StopIteration:
            tool, args = "finish", {"summary": "scripted run: out of script", "abandon": True}
        self.n += 1
        return LLMResponse(f"(scripted) {tool}", [ToolCall(f"call_{self.n}", tool, json.dumps(args))], model="scripted")


def main() -> int:
    from chefbot.agent.check.checker import UncheckedJudge
    from chefbot.bench.variants import Scene, write_variant
    from chefbot.scripts.run_agent import run

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default="fried_sausage", choices=sorted(SCRIPTS))
    ap.add_argument("--layout", type=int, default=5)
    ap.add_argument("--style", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    scene = Scene.from_dict({"layout": a.layout, **({"style": a.style} if a.style else {})})
    _, task, _ = write_variant(a.job, scene, a.out / "jobs", a.seed)
    result = run(task, a.seed, a.out, llm=ScriptedPolicy(SCRIPTS[a.job]), judge=UncheckedJudge(), operator=lambda reason: "abort",
                 quiet=False, noise="off", env="robocasa", video=a.video, plan_from="job")  # fmt: skip
    from chefbot.bench.metrics import write_score

    score = write_score(Path(result["run_dir"]))
    print(json.dumps({**{k: v for k, v in result.items() if k != "summary_text"}, "partial": score["partial_credit"]}, default=str))
    return 0 if result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
