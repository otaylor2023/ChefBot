"""Run a recorded run again with no LLM: every planner and executor reply is the one the run got (requests/*.json,
planner.json), in order, so the same seed gives the same robot run, for free. Used to add what the first run did
not record, like a code map or a video:

    python chefbot/scripts/codemap.py runs/cook/<x>/code_3.json -- -m chefbot.scripts.replay runs/<run> --video

It checks each request against the recorded one (the last tool result, i.e. what the robot's previous call
returned) and says where the two runs part: after that the replies no longer fit what happens, so stop there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from chefbot import library
from chefbot.agent.loop.llm import LLMResponse, ToolCall, parse_response


def _last_tool(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        if m.get("role") == "tool":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return None


class Replay:
    """Stands in for OpenRouterClient. Planner requests (their system prompt plans) take the planner's recorded
    replies; the others take the executor's."""

    def __init__(self, run: Path):
        self.executor = [json.loads(p.read_text()) for p in sorted((run / "requests").glob("*.json"))]
        self.planner = []
        for call in (json.loads((run / "planner.json").read_text()).get("calls") or []):
            for m in call.get("messages") or []:
                if m.get("role") == "assistant":
                    self.planner.append(m)
        self.i_exec = self.i_plan = 0
        self.parted: int | None = None

    def chat(self, messages, tools=None, **kw) -> LLMResponse:
        system = (messages[0].get("content") or "") if messages and messages[0].get("role") == "system" else ""
        if isinstance(system, list):   # content blocks (with cache_control)
            system = "".join(b.get("text") or "" for b in system if isinstance(b, dict))
        if system.startswith("You plan for a kitchen robot"):
            if self.i_plan >= len(self.planner):
                raise SystemExit("replay: the planner was asked more than it was in the recorded run")
            m = self.planner[self.i_plan]
            self.i_plan += 1
            calls = [ToolCall(c.get("id") or f"call_{k}", c["function"]["name"], c["function"].get("arguments") or "{}")
                     for k, c in enumerate(m.get("tool_calls") or [])]
            return LLMResponse(text=m.get("content") or None, tool_calls=calls)
        if self.i_exec >= len(self.executor):
            raise SystemExit(f"replay: the executor asked for reply {self.i_exec + 1}; the run recorded {len(self.executor)}")
        rec = self.executor[self.i_exec]
        self.i_exec += 1
        want, got = _last_tool(rec.get("messages") or []), _last_tool(messages)
        if want != got and self.parted is None:
            self.parted = self.i_exec
            print(f"replay: request {self.i_exec} (turn {rec.get('turn')}) differs from the recorded one:\n"
                  f"  recorded: {str(want)[:300]}\n  now:      {str(got)[:300]}", file=sys.stderr)
        return parse_response(rec["response"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", type=Path, help="where the new run goes (default: next to the old one)")
    library.add_argument(ap)  # default: the library the run recorded (start.json), else jack
    a = ap.parse_args(argv)
    run = a.run.resolve()
    start = json.loads((run / "start.json").read_text())
    replay = Replay(run)
    if start.get("library") and "--library" not in " ".join(sys.argv):
        os.environ["CHEFBOT_LIBRARY"] = start["library"]   # the library the run was recorded with (before any kitchen import)
    import chefbot.scripts.run_agent as ra

    ra.OpenRouterClient = lambda *args, **kw: replay
    sys.argv = ["run_agent", "--task", start["task_file"], "--env", start.get("env") or "symbolic", "--seed", str(start.get("seed", 0)),
                "--plan-from", "prompt", "--narrate", "--operator", "continue", "--out", str(a.out or run.parent)] \
        + (["--video"] if a.video else []) + ["--library", os.environ.get("CHEFBOT_LIBRARY", "jack")]
    code = ra.main()
    print(f"replay: {replay.i_plan}/{len(replay.planner)} planner and {replay.i_exec}/{len(replay.executor)} executor replies used; "
          + (f"the runs parted at request {replay.parted}" if replay.parted else "every request matched the recorded run"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
