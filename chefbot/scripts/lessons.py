"""Lessons across runs (agent/memory/lessons.py), offline: build a lessons file from past run logs, and show the
digest the planner and the executor would get. No LLM.

    python -m chefbot.scripts.lessons build --runs runs/ --env robocasa --out lessons_robocasa.json
    python -m chefbot.scripts.lessons digest lessons_robocasa.json --about "egg fridge pan plate" [--kitchen robocasa:2]
    python -m chefbot.scripts.lessons recall lessons_robocasa.json "place egg"

A run then uses the file with `run_agent --lessons lessons_robocasa.json` (and adds itself to it at the end).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chefbot.agent.memory.lessons import LessonStore, build


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="a lessons file from past runs (each run dir with a run.jsonl, searched recursively)")
    b.add_argument("--runs", type=Path, nargs="+", required=True)
    b.add_argument("--env", choices=["symbolic", "robocasa", "real"], help="only this env's runs (recommended)")
    b.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("digest", help="what a run would be shown")
    d.add_argument("file", type=Path)
    d.add_argument("--about", help="the request or plan text (default: everything)")
    d.add_argument("--kitchen", help="e.g. robocasa:2 (adds how the last run there left the doors and burners)")
    d.add_argument("--task", help="adds how the last runs of this task went")
    d.add_argument("--lines", type=int, default=8)
    d.add_argument("--chars", type=int, default=1200)
    r = sub.add_parser("recall", help="what recall_lessons(query) returns")
    r.add_argument("file", type=Path)
    r.add_argument("query", nargs="?", default="")
    a = ap.parse_args()
    if a.cmd == "build":
        dirs = [p.parent for root in a.runs for p in sorted(root.rglob("run.jsonl"))]
        store, used = build(dirs, a.env)
        store.save(a.out)
        print(f"{used} runs -> {len(store.stats)} lessons keys, {len(store.kitchens)} kitchens: {a.out}")
        print(store.digest(max_lines=12, max_chars=2000))
    elif a.cmd == "digest":
        print(LessonStore.load(a.file).digest(a.about, a.kitchen, a.task, a.lines, a.chars) or "(no lessons)")
    else:
        print("\n".join(LessonStore.load(a.file).recall(a.query)) or "(no lessons)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
