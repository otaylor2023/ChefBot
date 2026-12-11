"""Benchmark metrics from run folders: success, partial credit, pass^k, turns, tokens, cost, time, errors; and the report.

Every number comes from a run's own files (start.json, end.json, run.jsonl), so any past run can be scored again for
free: the success rules are read from the job file the run names (the current one if it moved), checked against the
kitchen the run ended in (end.json's world), and compared with what was recorded then.

    partial credit   the share of the job's success rules that hold: each `require`, each `forbid`, each expected or
                     forbidden tool, each `at_most`, the expected outcome; with `any_of`, the best alternative
    pass^k           per cell (recipe x scene x condition) over its seeds: the chance that k runs drawn from its n all
                     succeed, C(c, k) / C(n, k) (tau-bench); averaged over the cells with n >= k
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from chefbot.environments.success import check_success

REPO = Path(__file__).resolve().parents[2]


# -- scoring --------------------------------------------------------------------------------------------------------


def rule_count(rules: dict) -> int:
    return (len(rules.get("require", [])) + len(rules.get("forbid", [])) + len(rules.get("expect_tools", []))
            + len(rules.get("forbid_tools", [])) + len(rules.get("at_most") or {}) + (1 if rules.get("expect_outcome") else 0))  # fmt: skip


def score(rules: dict, lines: list[str], tools_called=(), outcome: str | None = None) -> dict:
    """check_success plus partial credit: {success, missing, forbidden_present, rules, rules_ok, partial}."""
    alternatives = rules["any_of"] if "any_of" in rules else [rules]
    best = None
    for alt in alternatives:
        r = check_success(alt, lines, list(tools_called), outcome)
        n = rule_count(alt)
        ok = n - len(r["missing"]) - len(r["forbidden_present"])
        r.update(rules=n, rules_ok=max(ok, 0), partial=(max(ok, 0) / n) if n else float(r["success"]))
        if best is None or (r["success"], r["partial"]) > (best["success"], best["partial"]):
            best = r
    return best


def pass_hat_k(n: int, c: int, k: int) -> float | None:
    """The chance that k of n runs (c of them successes), drawn without replacement, all succeed."""
    if k > n or n == 0:
        return None
    return math.comb(c, k) / math.comb(n, k)


# -- reading runs ---------------------------------------------------------------------------------------------------


def find_runs(root: Path) -> list[Path]:
    """Every run folder under `root` (one with start.json and end.json), or root itself if it is one."""
    root = Path(root)
    if (root / "end.json").exists() and (root / "start.json").exists():
        return [root]
    return sorted(p.parent for p in root.rglob("end.json") if (p.parent / "start.json").exists())


def _job_file(start: dict, extra_dirs=()) -> Path | None:
    """The job file a run names, else the job of that name here (or in the batch's jobs/)."""
    named = start.get("task_file")
    candidates = []
    if named:
        p = Path(named)
        candidates += [p if p.is_absolute() else REPO / p, REPO / "chefbot" / "jobs" / p.name]
        candidates += [Path(d) / p.name for d in extra_dirs]
    if start.get("task"):
        candidates.append(REPO / "chefbot" / "jobs" / f"{start['task']}.yaml")
    return next((c for c in candidates if c.exists()), None)


def tools_called(run_dir: Path) -> list[str]:
    path = run_dir / "run.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "action" and (r.get("result") or {}).get("success"):
            out.append(r["tool"])
    return out


def base_job(task: str) -> str:
    """The recipe a variant came from (fried_sausage__near_d2r0 -> fried_sausage)."""
    return task.split("__", 1)[0]


def rescore(run_dir: Path, extra_job_dirs=()) -> dict:
    """A run's row: what it was (task, env, layout, style, seed, models), how it ended, its score now and then."""
    from chefbot.environments.symbolic.scenario import load_yaml

    run_dir = Path(run_dir)
    start = json.loads((run_dir / "start.json").read_text())
    end = json.loads((run_dir / "end.json").read_text())
    env = start.get("env", "symbolic")
    totals = end.get("totals") or {}
    row = {
        "run_dir": str(run_dir), "task": start.get("task"), "job": base_job(start.get("task") or "?"), "env": env,
        "layout": start.get("layout"), "style": start.get("style"), "seed": start.get("seed"),
        "model": (start.get("models") or {}).get("agent"), "commit": start.get("git_commit"),
        "outcome": end.get("outcome"), "summary": end.get("summary"),
        "turns": totals.get("turns", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
        "completion_tokens": totals.get("completion_tokens", 0),
        "tokens": totals.get("prompt_tokens", 0) + totals.get("completion_tokens", 0),
        "cost": totals.get("cost_usd", 0.0), "wall_s": totals.get("wall_s", 0.0), "sim_s": totals.get("sim_s", 0.0),
        "errors": totals.get("errors", 0), "llm_errors": totals.get("llm_errors", 0),
        "check_failures": totals.get("check_failures", 0),
    }  # fmt: skip
    recorded = end.get("ground_truth") or {}
    row["recorded_success"] = recorded.get("success") if recorded else None
    job = _job_file(start, extra_job_dirs)
    rules = None
    if job is not None:
        task = load_yaml(job)
        section = task.get(env) if isinstance(task.get(env), dict) else {}
        rules = section.get("success") or task.get("success")
    world = end.get("world")
    if rules is not None and isinstance(world, list):
        s = score(rules, world, tools_called(run_dir), end.get("outcome") if env == "symbolic" else None)
        row.update(success=bool(s["success"]), partial=s["partial"], rules=s["rules"], rules_ok=s["rules_ok"],
                   missing=s["missing"], forbidden_present=s["forbidden_present"], rules_from=str(job))  # fmt: skip
        row["rescore_differs"] = row["recorded_success"] is not None and bool(row["recorded_success"]) != row["success"]
    else:  # no rules or no final kitchen: what was recorded
        row.update(success=bool(recorded.get("success")), partial=None, rules=None, rules_ok=None,
                   missing=recorded.get("missing", []), forbidden_present=recorded.get("forbidden_present", []),
                   rules_from="recorded" if recorded else "none", rescore_differs=False)  # fmt: skip
    try:
        from chefbot.scripts.eval_metrics import run_metrics

        m = run_metrics(run_dir)
        row.update(calls=m["calls"], repeat_fail=m["repeat_fail_in_window"] + m["repeat_fail_after_window"],
                   complete_refused=m["complete_refused"], finding_calls=m["finding_calls"])  # fmt: skip
    except Exception:  # noqa: BLE001  (an old or cut-short run.jsonl)
        pass
    return row


def write_score(run_dir: Path, row: dict | None = None) -> dict:
    """<run>/score.json: the bench's score of a run (the viewer, run_viewer.py, shows its partial credit)."""
    row = row or rescore(run_dir)
    keep = ("success", "partial", "rules", "rules_ok", "missing", "forbidden_present", "rules_from", "rescore_differs")
    score = {"partial_credit": row.get("partial"), **{k: row.get(k) for k in keep}, "scored_by": "chefbot/bench/metrics.py"}
    (Path(run_dir) / "score.json").write_text(json.dumps(score, indent=1, default=str))
    return score


def rescore_tree(roots: list[Path], env: str | None = None, include_explore: bool = False) -> list[dict]:
    rows = []
    for root in roots:
        for run in find_runs(root):
            if not include_explore and "explore" in run.name:
                continue
            try:
                row = rescore(run)
            except (json.JSONDecodeError, OSError, KeyError) as e:
                rows.append({"run_dir": str(run), "error": f"{type(e).__name__}: {e}"})
                continue
            if env and row["env"] != env:
                continue
            row.setdefault("condition", _group_of(run, root))
            rows.append(row)
    return rows


def _group_of(run: Path, root: Path) -> str:
    """A past run's condition: the folder it sits in under the root (midterm, evals/step6__...), else the root's name."""
    rel = run.relative_to(root) if run != root and root in run.parents else Path(run.name)
    return str(rel.parent) if str(rel.parent) != "." else root.name


# -- aggregation ----------------------------------------------------------------------------------------------------


def aggregate(rows: list[dict], by: tuple[str, ...], pass_k=(1,), cell=("job", "layout", "style", "condition", "scene")) -> list[dict]:
    """One row per value of `by`: runs, successes, success rate, mean partial credit, pass^k (over each cell's seeds),
    mean turns, tokens, cost, wall and sim time, errors; total cost."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if "error" in r and "outcome" not in r:
            continue
        groups[tuple(r.get(k) for k in by)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        n = len(rs)
        mean = lambda k: sum(float(r.get(k) or 0) for r in rs) / n  # noqa: E731
        partials = [r["partial"] for r in rs if r.get("partial") is not None]
        row = {**dict(zip(by, key)), "runs": n, "success": sum(bool(r.get("success")) for r in rs),
               "success_rate": sum(bool(r.get("success")) for r in rs) / n,
               "partial": sum(partials) / len(partials) if partials else None,
               "turns": mean("turns"), "tokens": mean("tokens"), "cost": mean("cost"), "cost_total": sum(float(r.get("cost") or 0) for r in rs),
               "wall_s": mean("wall_s"), "sim_s": mean("sim_s"), "errors": mean("errors"),
               "llm_errors": mean("llm_errors"), "check_failures": mean("check_failures"),
               "crashed": sum(r.get("outcome") == "crashed" for r in rs)}  # fmt: skip
        cells: dict[tuple, list[dict]] = defaultdict(list)
        for r in rs:
            cells[tuple(r.get(k) for k in cell)].append(r)
        for k in pass_k:
            vals = [v for c in cells.values() if (v := pass_hat_k(len(c), sum(bool(r.get("success")) for r in c), k)) is not None]
            row[f"pass^{k}"] = sum(vals) / len(vals) if vals else None
        out.append(row)
    return out


def _fmt(v, kind: str = "") -> str:
    if v is None:
        return "-"
    if kind == "pct":
        return f"{100 * v:.0f}%"
    if kind == "usd":
        return f"${v:.2f}"
    if kind == "time":
        v = int(round(v))
        return f"{v // 60}:{v % 60:02d}"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def markdown_table(agg: list[dict], by: tuple[str, ...], pass_k=(1,)) -> str:
    cols = [*by, "runs", "succ", "partial", *[f"pass^{k}" for k in pass_k], "turns", "tokens", "cost/run", "cost", "wall", "sim", "err"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for a in agg:
        cells = [str(a.get(k)) for k in by] + [str(a["runs"]), f"{a['success']}/{a['runs']}", _fmt(a["partial"], "pct")]
        cells += [_fmt(a.get(f"pass^{k}"), "pct") for k in pass_k]
        cells += [f"{a['turns']:.0f}", f"{a['tokens'] / 1000:.0f}k", _fmt(a["cost"], "usd"), _fmt(a["cost_total"], "usd"),
                  _fmt(a["wall_s"], "time"), _fmt(a["sim_s"], "time"), f"{a['errors']:.1f}"]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def runs_table(rows: list[dict]) -> str:
    cols = ["run", "job", "layout", "seed", "condition", "outcome", "succ", "partial", "missing / forbidden", "turns", "cost"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: (str(r.get("job")), str(r.get("condition")), str(r.get("run_dir")))):
        if "outcome" not in r:
            lines.append(f"| {Path(r['run_dir']).name} | error | | | | {r.get('error', '')[:60]} | | | | | |")
            continue
        why = "; ".join(list(r.get("missing") or []) + [f"forbidden {p}" for p in r.get("forbidden_present") or []])
        mark = ("yes" if r["success"] else "no") + (" (recorded differs)" if r.get("rescore_differs") else "")
        lines.append(f"| {Path(r['run_dir']).name} | {r['job']} | {r.get('layout')} | {r.get('seed')} | {r.get('condition')} | "
                     f"{r['outcome']} | {mark} | {_fmt(r.get('partial'), 'pct')} | {why.replace('|', '/')[:90]} | {r['turns']} | "
                     f"{_fmt(r['cost'], 'usd')} |")  # fmt: skip
    return "\n".join(lines)


def report(rows: list[dict], title: str, pass_k=(1,), notes: list[str] = ()) -> tuple[str, dict]:
    """(markdown, json) for a set of rows: per recipe, per condition, per recipe x condition, per layout, every run."""
    pass_k = tuple(pass_k)
    tables = {
        "per_recipe": aggregate(rows, ("job",), pass_k),
        "per_condition": aggregate(rows, ("condition",), pass_k),
        "per_recipe_condition": aggregate(rows, ("job", "condition"), pass_k),
        "per_layout": aggregate(rows, ("layout", "style"), pass_k),
        "all": aggregate([{**r, "all": "all"} for r in rows], ("all",), pass_k),
    }
    md = [f"# {title}", ""] + [f"- {n}" for n in notes] + ([""] if notes else [])
    for name, by in (("all", ("all",)), ("per_recipe", ("job",)), ("per_condition", ("condition",)),
                     ("per_recipe_condition", ("job", "condition")), ("per_layout", ("layout", "style"))):  # fmt: skip
        md += [f"## {name.replace('_', ' ')}", "", markdown_table(tables[name], by, pass_k), ""]
    md += ["## runs", "", runs_table(rows), ""]
    return "\n".join(md), {"title": title, "notes": list(notes), "pass_k": list(pass_k), **tables, "runs": rows}


# -- cost estimate --------------------------------------------------------------------------------------------------


def past_costs(roots: list[Path], env: str = "robocasa") -> dict:
    """{job: [cost per past run]} from runs with LLM cost under `roots` (scored or not), and "*" for all of them."""
    out: dict[str, list[float]] = defaultdict(list)
    for root in roots:
        if not Path(root).exists():
            continue
        for run in find_runs(Path(root)):
            if "explore" in run.name:
                continue
            try:
                start = json.loads((run / "start.json").read_text())
                end = json.loads((run / "end.json").read_text())
            except (json.JSONDecodeError, OSError):
                continue
            totals = end.get("totals") or {}
            cost = totals.get("cost_usd") or 0.0
            if start.get("env") != env or cost <= 0.02 or totals.get("turns", 0) < 25:  # stopped at its first calls (a debugging run)
                continue
            out[base_job(start.get("task") or "?")].append(float(cost))
            out["*"].append(float(cost))
    return dict(out)


def estimate(items_by_job: dict[str, int], history: dict, per_run_cap: float, unseen_factor: float = 1.25,
             unseen: dict[str, int] | None = None) -> dict:
    """Expected cost of runs per job from its past runs' mean (else every past run's mean), runs in kitchens no past run
    saw scaled by `unseen_factor`, each capped at `per_run_cap`; and the worst case (every run at its cap)."""
    overall = history.get("*") or [0.5]
    mean_all = sum(overall) / len(overall)
    per_job, total = {}, 0.0
    for job, n in items_by_job.items():
        costs = history.get(job)
        base = sum(costs) / len(costs) if costs else mean_all
        new = (unseen or {}).get(job, 0)
        expected = min(base, per_run_cap) * (n - new) + min(base * unseen_factor, per_run_cap) * new
        per_job[job] = {"runs": n, "past_runs": len(costs or []), "mean_past": round(base, 3), "expected": round(expected, 2),
                        "from": "own past runs" if costs else "all past RoboCasa runs"}  # fmt: skip
        total += expected
    runs = sum(items_by_job.values())
    return {"runs": runs, "expected": round(total, 2), "worst_case": round(runs * per_run_cap, 2), "per_job": per_job,
            "past_runs": len(overall), "mean_past_run": round(mean_all, 3), "max_past_run": round(max(overall), 3)}  # fmt: skip
