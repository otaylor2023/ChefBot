"""Before / after for lessons across runs in RoboCasa (agent/memory/lessons.py), free: no LLM.

Two episodes of jobs/lessons_rc_egg.yaml (layout 2: the pan onto burner_3 and the egg into the pan) through
run_agent, the whole harness (TASK STATE, tools, the lessons file, video), with a scripted policy in the LLM's place.
Episode 1 starts with an empty lessons file; episode 2 with the file episode 1 left.

The physical failure is RoboCasa's own (97 past runs: the egg into a pan on a burner, "failed 30/33, timeout"); the
egg goes into the same pan while it is still on the counter (checked 2026-12-05), and the pan then carries it to the
burner. A third run, episode 2 without lessons, is the control (the simulator is deterministic for the same calls).

The policy decides only from what the agent is sent: each call's result and the TASK STATE, its LESSONS section
included; never the simulator. Without lessons it follows the plan's order (the pan to the burner, then the egg into
it), retrying a failed place `--retries` times, then stands in front of the pan's burner and places again. With a
LESSONS line saying "place egg in pan on burner" fails at least half the time, it puts the egg in the pan first,
while the pan is on the counter, then carries the pan to the burner. So the difference is caused by the lessons file.

    python -m chefbot.scripts.lessons_showcase --out ../showcase/lessons/runs [--no-video] [--retries 2]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from chefbot.scripts import run_agent
from chefbot.scripts.lessons_curve import ScriptedAgent

REPO = Path(__file__).resolve().parents[2]
JOB = REPO / "chefbot/jobs/lessons_rc_egg.yaml"
_LESSON = re.compile(r"place egg in pan on burner: failed (\d+)/(\d+)")


def _lessons_section(state: str) -> str:
    if "LESSONS FROM PAST RUNS" not in state:
        return ""
    return state.split("LESSONS FROM PAST RUNS", 1)[1].split("\n\n", 1)[0]


def egg_first(agent) -> bool:
    """LESSONS says the egg fails to go into a pan on a burner at least half the time: do it before the pan goes there."""
    m = _LESSON.search(_lessons_section(agent.state))
    return bool(m) and int(m.group(1)) * 2 >= int(m.group(2))


def _do(tool: str, args: dict):
    """One call; a motion that came back still running is waited for. Returns the final result."""
    r = yield tool, args
    while r is not None and r.get("success") and (r.get("data") or {}).get("status") == "moving":
        r = yield "wait", {"timeout_s": 60}
    return r


def _at(target: str):
    yield from _do("go_to", {"place": target})
    yield from _do("detect", {})
    return (yield from _do("align", {"id": target}))


def _pan_to_burner():
    yield from _at("pan")
    yield from _do("pick_up", {"id": "pan"})
    yield from _do("go_to", {"place": "stove"})
    yield from _do("detect", {})
    yield from _do("align", {"id": "burner_3"})
    return (yield from _do("place", {"id": "burner_3"}))


def policy(agent, retries: int):
    if egg_first(agent):  # the lesson: the egg into the pan while it is on the counter, then the pan to the burner
        yield "set_status", {"step_id": "s1", "status": "active"}
        yield from _at("egg")
        yield from _do("pick_up", {"id": "egg"})
        yield from _at("pan")
        yield from _do("place", {"id": "pan"})
        yield from _pan_to_burner()
        yield "complete", {"step_id": "s1"}
        r = yield "complete", {"step_id": "s2"}
    else:  # the plan's order
        yield "set_status", {"step_id": "s1", "status": "active"}
        yield from _pan_to_burner()
        yield "complete", {"step_id": "s1"}
        yield "set_status", {"step_id": "s2", "status": "active"}
        yield from _at("egg")
        yield from _do("pick_up", {"id": "egg"})
        yield from _at("pan")
        for _ in range(1 + retries):
            r = yield from _do("place", {"id": "pan"})
            if r["success"]:
                break
        if not r["success"]:  # another way: stand in front of the pan's burner, and place again
            yield from _do("go_to", {"place": "stove"})
            yield from _do("detect", {})
            yield from _do("align", {"id": "burner_3"})
            yield from _do("place", {"id": "pan"})
        r = yield "complete", {"step_id": "s2"}
    if r["success"]:
        yield "finish", {"summary": "the pan is on burner_3 with the egg in it"}
    else:
        yield "finish", {"summary": "the egg is not in the pan", "abandon": True}


def episode(out: Path, lessons: Path, retries: int, video: bool) -> dict:
    agent = ScriptedAgent(policy, retries=retries)
    r = run_agent.run(JOB, 0, out, llm=agent, operator=lambda reason: "abort", quiet=True, env="robocasa",
                      lessons=lessons, reflect=False, video=video, video_speed=2)  # fmt: skip
    run_dir = Path(r["run_dir"])
    actions = [json.loads(x) for x in (run_dir / "run.jsonl").read_text().splitlines()]
    actions = [a for a in actions if a["kind"] == "action"]
    return {"run_dir": str(run_dir), "success": bool(r["success"]), "outcome": r["outcome"], "turns": len(actions),
            "failed_calls": sum(not a["result"]["success"] for a in actions),
            "sim_s": round(actions[-1]["t"], 1) if actions else 0.0,
            "video": str(run_dir / "video.mp4") if video else None, "lessons_seen": first_lessons(run_dir),
            "failed": [f"{a['tool']}({a['args'].get('id', '')}): {a['result']['error']}" for a in actions
                       if not a["result"]["success"]]}  # fmt: skip


def first_lessons(run_dir: Path) -> str:
    """The LESSONS section of the first TASK STATE the run sent (requests/0001.json)."""
    path = run_dir / "requests" / "0001.json"
    if not path.exists():
        return ""
    text = json.dumps(json.loads(path.read_text()))
    messages = json.loads(path.read_text()).get("messages") or []
    last = messages[-1]["content"] if messages else text
    last = last if isinstance(last, str) else "".join(x.get("text", "") for x in last)
    return _lessons_section(last).strip("\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lessons = a.out / "lessons.json"
    if lessons.exists():
        lessons.unlink()
    rows = []
    for name, path in (("episode1", lessons), ("episode2_lessons", lessons), ("episode2_none", None)):
        row = episode(a.out / name, path, a.retries, not a.no_video)
        row["episode"], row["lessons_file"] = name, str(path) if path else None
        rows.append(row)
        print(json.dumps(row), flush=True)
    (a.out / "results.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
