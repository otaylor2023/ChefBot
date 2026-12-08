"""From a dish's name to a cooked dish in the simulator, in one command.

    python -m chefbot.scripts.cook "uova in purgatorio"
    python -m chefbot.scripts.cook "salsiccia e funghi" --seed 1 --max-cost 3
    python -m chefbot.scripts.cook "uova in purgatorio" --env robocasa --video --open
    python -m chefbot.scripts.cook "uovo sbattuto" --code-map --open   # + which repo code each step ran

At the end it writes runs/cook/<date>_<dish>/trace.html (chefbot/scripts/trace_view.py): every LLM call with what it
was sent and answered, the code checks between them, the plan, each executor turn, and the outcome (and the video).

Runs the three stages, each one the script you can also run by hand, and prints where each left its trace:

  1. recipe_planning/find_recipe.py <dish> --job   web search, recipe data, English, Jack's steps, his job
  2. chefbot.scripts.web_job <find run>             the ingredients mapped onto this kitchen -> chefbot/jobs/web_<dish>.yaml
  3. chefbot.scripts.run_agent --plan-from prompt   our planner (grounded done_when, deadlines) and the executor

The keys come from ChefBot/.env (OPENROUTER_API_KEY). A stage that fails stops the run and says which.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from chefbot import library
from chefbot.scripts import book

REPO = Path(__file__).resolve().parents[2]


def _env() -> dict:
    env = dict(os.environ)
    dotenv = REPO / ".env"
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#") and key.strip() not in env:
                env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _stage(name: str, cmd: list[str], cwd: Path, log: Path, code_map: Path | None = None, may_fail: bool = False) -> str:
    if code_map:   # same command, run under codemap.py, which records the repo code each step uses
        cmd = [cmd[0], str(REPO / "chefbot" / "scripts" / "codemap.py"), str(code_map), "--"] + cmd[1:]
    print(f"\n== {name}\n   {' '.join(cmd)}", flush=True)
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True)
    out = p.stdout + p.stderr
    log.write_text(out)
    print(f"   {time.time() - t:.0f} s, exit {p.returncode}  (output: {log})")
    if p.returncode != 0:
        print("\n".join("   | " + line for line in out.strip().splitlines()[-15:]))
        # the cook stage exits 1 when the dish fails its ground-truth check: the run still ended and has a verdict,
        # so its summary and trace are still written (artifacts are separate from whether the dish succeeded)
        if not (may_fail and re.search(r"^ground truth: ", out, re.M)):
            raise SystemExit(f"stage '{name}' failed")
    return out


def _find_and_map(a, py: str, slug: str, logs: Path):
    """Stages 1 and 2: the recipe from the web, mapped onto this kitchen as chefbot/jobs/web_<dish>.yaml."""
    out = _stage("1. find the recipe and split it into steps",
                 [py, "find_recipe.py", a.dish, "--job", "--pick", str(a.pick)], REPO / "recipe_planning", logs / "1_find.txt",
                 logs / "code_1.json" if a.code_map else None)
    m = re.search(r"^run: (.+)$", out, re.M)
    if not m:
        raise SystemExit("find_recipe printed no run folder")
    find_run = (REPO / "recipe_planning" / m.group(1).strip()).resolve()
    chosen = re.search(r"^chosen .*?: (.+)\n\s+(\S+)", out, re.M)

    job = REPO / "chefbot" / "jobs" / f"web_{slug}.yaml"
    out = _stage("2. map it onto the kitchen", [py, "-m", "chefbot.scripts.web_job", str(find_run), "--name", f"web_{slug}",
                                                "--out", str(job)], REPO, logs / "2_kitchen.txt",
                 logs / "code_2.json" if a.code_map else None)
    mapping = [line.strip() for line in out.splitlines() if "->" in line and line.startswith("  ")]

    return job, find_run, chosen, mapping


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dish")
    ap.add_argument("--seed", type=int, default=0)
    library.add_argument(ap)  # passed on to find_recipe, web_job and run_agent (CHEFBOT_LIBRARY)
    ap.add_argument("--max-cost", type=float, default=3.0, help="the cooking run's LLM budget (USD)")
    ap.add_argument("--pick", type=int, default=1, help="which ranked recipe page to use")
    ap.add_argument("--env", default="symbolic", choices=["symbolic", "robocasa"])
    ap.add_argument("--video", action="store_true", help="record the robocasa run (runs/<run>/video.mp4, shown in the trace)")
    ap.add_argument("--open", action="store_true", help="open the trace page in the browser at the end")
    ap.add_argument("--find-only", action="store_true",
                    help="stop after stage 2: the recipe is downloaded, mapped onto the kitchen and added to the recipe book")
    ap.add_argument("--job", type=Path, help="skip stages 1 and 2: cook this job (a favourite or a recipe downloaded before)")
    ap.add_argument("--code-map", action="store_true",
                    help="record which repo files and functions each step runs (code_<stage>.json; a code tree in the trace)")
    a = ap.parse_args(argv)

    py = sys.executable
    slug = re.sub(r"[^a-z0-9]+", "_", a.dish.lower()).strip("_")
    logs = REPO / "runs" / "cook" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{slug}"
    logs.mkdir(parents=True, exist_ok=True)

    find_run, chosen, mapping = None, None, []
    if a.job:
        job = a.job.resolve()
        known = book.entry_for(job)  # a recipe downloaded before: its search, for the trace and the story
        if known and known.get("find_run"):
            find_run = Path(known["find_run"])
    else:
        job, find_run, chosen, mapping = _find_and_map(a, py, slug, logs)
        if a.find_only:
            entry = book.add_downloaded(a.dish, job, find_run, a.library)
            (logs / "summary.json").write_text(json.dumps({"dish": a.dish, "job": str(job), "find_run": str(find_run),
                                                           "book": entry, "mapping": mapping}, indent=1, ensure_ascii=False))
            print(f"\n== {a.dish}: downloaded\n   book: {entry['title']}  ({job.name})")
            return 0
        try:  # a full cook files the recipe too, so the front lists it under Downloaded whoever started it
            entry = book.add_downloaded(a.dish, job, find_run, a.library)
            print(f"   book: {entry['title']}  ({job.name})")
        except Exception as exc:
            print(f"   book: not added ({type(exc).__name__}: {exc})")
    if a.env == "robocasa" and "robocasa:" not in job.read_text():
        from chefbot.scripts.web_job import ROBOCASA_MODELS
        raise SystemExit(f"{job.name} has no robocasa section: RoboCasa has no model for one of its objects (it has "
                         f"{', '.join(sorted(ROBOCASA_MODELS))}). Run this dish with --env symbolic.")
    out = _stage("3. plan and cook", [py, "-m", "chefbot.scripts.run_agent", "--task", str(job), "--env", a.env,
                                      "--plan-from", "prompt", "--narrate", "--operator", "continue", "--seed", str(a.seed),
                                      "--max-cost", str(a.max_cost)] + (["--video"] if a.video else []), REPO, logs / "3_cook.txt",
                 logs / "code_3.json" if a.code_map else None, may_fail=True)
    run_dir = re.search(r"^conversation: (.+)/conversation\.html$", out, re.M)
    verdict = re.search(r"^ground truth: (.+)$", out, re.M)
    line = re.search(r"^\S+ · .+$", out, re.M)
    summary = {
        "dish": a.dish, "recipe": chosen.group(1) if chosen else None, "url": chosen.group(2) if chosen else None,
        "mapping": mapping, "job": str(job), "find_run": str(find_run) if find_run else None,
        "run": run_dir.group(1) if run_dir else None, "result": verdict.group(1) if verdict else None,
        "run_line": line.group(0) if line else None,
    }
    (logs / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\n== {a.dish}: {summary['result']}\n   {summary['run_line']}\n   recipe: {summary['recipe']}  {summary['url']}")
    print("   kitchen: " + "; ".join(mapping))
    from chefbot.scripts.trace_view import build
    page = build(logs)
    print(f"   trace: {page}\n   all of it: {logs}")
    if a.open:
        import webbrowser
        webbrowser.open(page.as_uri())
    return 0 if summary["result"] and summary["result"].startswith("SUCCESS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
