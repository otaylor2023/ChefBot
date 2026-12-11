"""Run a stage of the cook pipeline and record which of the repo's code it used, step by step.

    python chefbot/scripts/codemap.py OUT.json -- -m chefbot.scripts.web_job <args>     # a module, like python -m
    python chefbot/scripts/codemap.py OUT.json -- find_recipe.py <args>                 # a script, like python x.py

Every Python function call in the repo's own files is counted (sys.setprofile; not robocasa, robosuite or libraries),
and every repo file opened for reading (prompts, jobs, timing tables). Counts go to the step that was running: a step
starts when one of the functions in BOUNDARIES is entered and ends when it returns, so a replan inside turn 5 is the
replan's, and the code after it is turn 5's again. trace_view.py lines the steps up with the cards of the trace page.

Only the standard library here: it runs from any folder (recipe_planning/ for stage 1) before the target is imported.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import runpy
import sys
import threading
import time
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKIP = (os.sep + "tests" + os.sep, os.sep + "runs" + os.sep, "site-packages", os.path.abspath(__file__))

# (file relative to the repo, function's qualified name) -> step label. "#" in a label is replaced by how many times
# that label has started before (plan#: plan0, plan1 ...). The trace page maps labels to its cards.
BOUNDARIES = {
    ("recipe_planning/recipe_ir/find.py", "search"): "search",
    ("recipe_planning/recipe_ir/find.py", "check"): "pages",
    ("recipe_planning/recipe_ir/find.py", "translate"): "translate",
    ("recipe_planning/recipe_ir/recipe_pipeline.py", "run_pipeline"): "extract",
    ("recipe_planning/recipe_ir/to_job.py", "compile_job"): "jackjob",
    ("chefbot/scripts/web_job.py", "map_items"): "map",
    ("chefbot/scripts/web_job.py", "build_job"): "job",
    ("chefbot/agent/plan/planner.py", "Planner.plan"): "plan#",
    ("chefbot/agent/plan/planner.py", "Planner.replan"): "plan#",
    ("chefbot/agent/harnesses/plan_loop/runner.py", "AgentRunner.run"): "exec",
    ("chefbot/agent/harnesses/plan_loop/runner.py", "AgentRunner._turn"): "turn@",
    ("chefbot/agent/harnesses/plan_loop/runner.py", "AgentRunner._write_end"): "end",
}


class Recorder:
    def __init__(self):
        self.code: dict = {}                 # code object -> function id, or -1 when it is not the repo's
        self.funcs: list[list] = []          # id -> [file, qualname, first line]
        self.bound: dict[int, str] = {}      # function id -> boundary label
        self.calls = defaultdict(Counter)    # step label -> function id -> calls
        self.reads = defaultdict(Counter)    # step label -> repo file -> opens
        self.order: list[str] = []           # step labels in the order they first started
        self.stack: list[tuple[object, str]] = []   # (frame, label) of the boundaries we are inside
        self.started = Counter()
        self.turn = 0
        self.label = "setup"
        self.order.append("setup")

    def fid(self, code) -> int:
        f = self.code.get(code)
        if f is None:
            path = code.co_filename   # "<frozen os>", "<string>", attrs' generated code: not a file, not ours
            if not os.path.isabs(path) or not path.endswith(".py") or not path.startswith(REPO + os.sep) \
                    or any(s in path for s in SKIP):
                f = -1
            else:
                f = len(self.funcs)
                rel = os.path.relpath(path, REPO)
                name = getattr(code, "co_qualname", code.co_name)
                self.funcs.append([rel, name, code.co_firstlineno])
                if (rel, name) in BOUNDARIES:
                    self.bound[f] = BOUNDARIES[(rel, name)]
            self.code[code] = f
        return f

    def __call__(self, frame, event, arg):
        if event == "call":
            f = self.fid(frame.f_code)
            if f < 0:
                return
            b = self.bound.get(f)
            if b is not None:
                if "@" in b:
                    self.turn += 1
                    b = b.replace("@", str(self.turn))
                elif "#" in b:
                    base = b.replace("#", "")
                    b, self.started[base] = f"{base}{self.started[base]}", self.started[base] + 1
                self.stack.append((frame, self.label))
                self.label = b
                if b not in self.calls:
                    self.order.append(b)
            self.calls[self.label][f] += 1
        elif event == "return" and self.stack and self.stack[-1][0] is frame:
            self.label = self.stack.pop()[1]

    def opened(self, file, mode="r"):
        try:
            path = os.path.abspath(os.fspath(file))
        except TypeError:
            return
        if "r" in mode and "+" not in mode and path.startswith(REPO + os.sep) and not any(s in path for s in SKIP[1:3]) \
                and os.path.isfile(path):
            self.reads[self.label][os.path.relpath(path, REPO)] += 1

    def dump(self, out: str, argv: list[str], t0: float, code: int) -> None:
        steps = [{"label": k, "calls": {str(f): n for f, n in self.calls[k].items()}, "reads": dict(self.reads[k])}
                 for k in self.order if self.calls[k] or self.reads[k]]
        data = {"argv": argv, "cwd": os.getcwd(), "repo": REPO, "seconds": round(time.time() - t0, 1), "exit": code,
                "funcs": self.funcs, "steps": steps}
        with io.open(out, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--":
        raise SystemExit(__doc__)
    out, target = os.path.abspath(argv[0]), argv[2:]
    rec = Recorder()
    real_open = builtins.open

    def traced_open(file, mode="r", *a, **kw):
        rec.opened(file, mode)
        return real_open(file, mode, *a, **kw)

    builtins.open = io.open = traced_open
    t0, code = time.time(), 0
    if target[0] == "-m":
        sys.argv, sys.path[0] = [target[1]] + target[2:], os.getcwd()
    else:
        sys.argv, sys.path[0] = target, os.path.dirname(os.path.abspath(target[0]))
    threading.setprofile(rec)
    sys.setprofile(rec)
    try:
        if target[0] == "-m":
            runpy.run_module(target[1], run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(target[0], run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, file=sys.stderr)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
        builtins.open = io.open = real_open
        rec.dump(out, target, t0, code)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
