"""Run a benchmark spec: each run is run_agent in its own process (eval_agent.run_one), on a variant job written into
the batch, under a hard total budget; after each run its Harbor trace (to_harbor.py) and a line in results.jsonl.

    runs/bench/<stamp>_<spec>/
      spec.yaml            the spec as run
      plan.json            every run planned, with its variant job, and the cost estimate
      jobs/                the variant job files
      runs/                run_agent's run folders
      maps/                per run: the map it started from, when not the env's (explore, fixtures_only)
      harbor/              the Harbor jobs (one per run) and index.json / index.md
      results.jsonl        one line per finished run (a re-run with --resume skips these)
      report.md, report.json

The budget: a run starts only if what the finished runs cost, plus every run in flight at its cap, plus its own cap,
fits under max_total_cost; per run, run_agent --max-cost and the job's own limit lowered to the cap. A run can pass
its cap by its last LLM call (the loop checks after each), so keep max_total_cost a little under the money there is.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import yaml

from chefbot.bench import metrics
from chefbot.bench.spec import RunItem, Spec
from chefbot.bench.variants import REPO, map_dir_for, write_variant


class Budget:
    """The hard total cap: reserve a run's cap before it starts, settle it with what it cost."""

    def __init__(self, total: float, per_run: float, spent: float = 0.0):
        self.total, self.per_run, self.spent, self.reserved = float(total), float(per_run), float(spent), 0.0
        self._lock = threading.Lock()

    def reserve(self) -> bool:
        with self._lock:
            if self.spent + self.reserved + self.per_run > self.total + 1e-9:
                return False
            self.reserved += self.per_run
            return True

    def settle(self, cost: float) -> None:
        with self._lock:
            self.reserved -= self.per_run
            self.spent += float(cost or 0.0)


def run_flags(spec: Spec, item: RunItem, run_out: Path, memory: Path | None) -> list[str]:
    """run_agent's flags for a run (without --task, --seed, --out, which run_one adds)."""
    flags = ["--env", spec.env, "--max-cost", str(spec.per_run_cost), "--noise", spec.noise, "--plan-from", spec.plan_from_for(item)]
    if memory is not None:
        flags += ["--memory", str(memory)]
    flags += [f.replace("{run}", str(run_out)) for f in item.condition.flags]
    return flags


def unknown_flags(flags: list[str]) -> list[str]:
    """The --flags run_agent here does not take (a condition written for another thread's branch: --lessons)."""
    try:
        text = subprocess.run([sys.executable, "-m", "chefbot.scripts.run_agent", "--help"], cwd=REPO, capture_output=True,
                              text=True, timeout=120).stdout  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return []
    return sorted({f for f in flags if f.startswith("--") and f not in text})


def start_map(item: RunItem, task_path: Path, variant: str, layout: int, style: int, seed: int, batch: Path) -> tuple[Path | None, dict]:
    """The map file the run starts from (--memory), made before it (free): None for the env's own map."""
    mode = item.condition.map
    if mode == "given":
        return None, {}
    out = batch / "maps" / item.id
    out.mkdir(parents=True, exist_ok=True)
    if mode == "explore":
        proc = subprocess.run([sys.executable, "-m", "chefbot.scripts.explore_sim", "--task", str(task_path), "--seed", str(seed),
                               "--out", str(out)], cwd=REPO, capture_output=True, text=True)  # fmt: skip
        (out / "explore.log").write_text(proc.stdout[-20000:] + "\n" + proc.stderr[-5000:])
        if not (out / "kitchen.yaml").exists():  # (it can exit non-zero on the way out, after writing the map)
            raise RuntimeError(f"explore_sim failed: {(proc.stderr or proc.stdout).strip().splitlines()[-1:]}")
        compare = json.loads((out / "compare.json").read_text()) if (out / "compare.json").exists() else {}
        memory = out / "memory.yaml"
        shutil.copy(out / "kitchen.yaml", memory)  # run_agent --memory saves over it at the end; keep the explored map
        return memory, {"explored": f"{sum(c['right'] for c in compare.values())}/{len(compare)}"}
    if mode == "fixtures_only":
        semantic = map_dir_for(variant, layout, style) / "semantic_map.yaml"
        if not semantic.exists():  # the env builds it on first use: build the scene once (free)
            from chefbot.bench.scenes import check_scene

            check_scene(task_path, seed)
        m = yaml.safe_load(semantic.read_text())
        m["objects"] = {}
        memory = out / "memory.yaml"
        memory.write_text(yaml.safe_dump(m, sort_keys=False))
        return memory, {}
    raise ValueError(mode)


def harbor_export(run_dir: Path, harbor: Path) -> dict:
    """to_harbor.py on a run, in its own process (the viewer thread changes it); the trial folder, or the error."""
    proc = subprocess.run([sys.executable, "-m", "chefbot.scripts.to_harbor", str(run_dir), "--out", str(harbor)], cwd=REPO,
                          capture_output=True, text=True)  # fmt: skip
    trial = next((l.split(":", 1)[1].strip() for l in proc.stdout.splitlines() if l.startswith("harbor trial:")), None)
    if proc.returncode != 0 or not trial:
        return {"harbor": None, "harbor_error": ((proc.stderr or proc.stdout).strip().splitlines() or ["?"])[-1][:300]}
    return {"harbor": trial}


def write_harbor_index(batch: Path, rows: list[dict]) -> None:
    harbor = batch / "harbor"
    harbor.mkdir(exist_ok=True)
    index = [{k: r.get(k) for k in ("id", "job", "variant", "layout", "style", "seed", "condition", "success", "partial", "cost",
                                     "run_dir", "harbor", "harbor_error")} for r in rows]  # fmt: skip
    (harbor / "index.json").write_text(json.dumps(index, indent=1, default=str))
    lines = ["# Harbor traces of this batch", "", "| run | succ | partial | trial |", "|---|---|---|---|"]
    for r in index:
        trial = r["harbor"] or f"export failed: {r.get('harbor_error')}"
        part = "-" if r.get("partial") is None else f"{100 * r['partial']:.0f}%"
        lines.append(f"| {r['id']} | {'yes' if r.get('success') else 'no'} | {part} | {trial} |")
    lines += ["", f"browse: <assignment2-harness>/.venv/bin/harbor view {harbor}"]
    (harbor / "index.md").write_text("\n".join(lines) + "\n")


def plan(spec: Spec, batch: Path) -> list[dict]:
    """Every run of the spec, its variant job written into batch/jobs."""
    out = []
    for item in spec.items():
        variant, path, changed = write_variant(item.recipe, item.scene, batch / "jobs", item.seed, spec.per_run_cost)
        out.append({"id": item.id, "item": item, "job": item.recipe, "variant": variant, "task_file": str(path),
                    "layout": changed["layout"], "style": changed["style"], "seed": item.seed, "condition": item.condition.name,
                    "scene": item.scene_key, "tags": list(item.scene.tags), "changed": changed})  # fmt: skip
    return out


def unseen_runs(planned: list[dict], history_layouts: dict[str, set]) -> dict[str, int]:
    """Per job, the runs in a kitchen (layout, style) none of its past runs was in."""
    out: dict[str, int] = {}
    for p in planned:
        if (p["layout"], p["style"]) not in history_layouts.get(p["job"], set()):
            out[p["job"]] = out.get(p["job"], 0) + 1
    return out


def history_layouts(roots: list[Path]) -> dict[str, set]:
    out: dict[str, set] = {}
    for root in roots:
        for run in metrics.find_runs(root) if Path(root).exists() else []:
            try:
                s = json.loads((run / "start.json").read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if s.get("env") == "robocasa":
                out.setdefault(metrics.base_job(s.get("task") or "?"), set()).add((s.get("layout"), s.get("style")))
    return out


def cost_estimate(spec: Spec, planned: list[dict]) -> dict:
    roots = [REPO / "runs", *spec.history]
    by_job: dict[str, int] = {}
    for p in planned:
        by_job[p["job"]] = by_job.get(p["job"], 0) + 1
    est = metrics.estimate(by_job, metrics.past_costs(roots), spec.per_run_cost, unseen=unseen_runs(planned, history_layouts(roots)))
    est["history"] = [str(r) for r in roots]
    est["fits_budget"] = est["expected"] <= spec.max_total_cost
    return est


def execute(spec: Spec, batch: Path, planned: list[dict], log=print, runner=None, export=None) -> list[dict]:
    """Run every planned run not already in batch/results.jsonl, under the budget. runner(task, seed, out, flags) ->
    run_agent's result dict (default eval_agent.run_one); export(run_dir, harbor_dir) -> {harbor, harbor_error}
    (default harbor_export). Tests pass stand-ins."""
    from chefbot.scripts.eval_agent import run_one

    runner = runner or run_one
    export = export or harbor_export
    results_path = batch / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    budget = Budget(spec.max_total_cost, spec.per_run_cost, spent=sum(float(r.get("cost") or 0) for r in done.values()))
    todo = [p for p in planned if p["id"] not in done]
    log(f"{len(done)} runs already done (${budget.spent:.2f}); {len(todo)} to run; budget ${spec.max_total_cost:.2f}, "
        f"${spec.per_run_cost:.2f} per run, {spec.parallel} at once")  # fmt: skip
    lock = threading.Lock()
    rows = list(done.values())
    (batch / "runs").mkdir(parents=True, exist_ok=True)

    def one(p: dict) -> dict:
        item: RunItem = p["item"]
        t0 = time.time()
        row = {k: v for k, v in p.items() if k != "item"}
        try:
            memory, pre = start_map(item, Path(p["task_file"]), p["variant"], p["layout"], p["style"], p["seed"], batch)
            row.update(pre)
            flags = run_flags(spec, item, batch / "runs", memory)
            row["flags"] = flags
            result = runner(Path(p["task_file"]), p["seed"], batch / "runs", flags)
        except Exception as e:  # noqa: BLE001  (a failed pre-step: the run did not happen, it cost nothing)
            result = {"outcome": "crashed", "success": False, "error": f"{type(e).__name__}: {e}"}
        row["bench_wall_s"] = round(time.time() - t0, 1)
        run_dir = result.get("run_dir")
        if run_dir and (Path(run_dir) / "end.json").exists():
            scored = metrics.rescore(Path(run_dir), [batch / "jobs"])
            metrics.write_score(Path(run_dir), scored)
            row.update({k: v for k, v in scored.items() if k not in ("job", "condition")})
            row.update(export(Path(run_dir), batch / "harbor"))
        else:
            totals = result.get("totals") or {}
            row.update(outcome=result.get("outcome", "crashed"), success=False, partial=0.0, cost=totals.get("cost_usd", 0.0),
                       turns=totals.get("turns", 0), tokens=0, error=(result.get("error") or "")[-800:], run_dir=run_dir)  # fmt: skip
        return row

    pending: dict = {}
    stopped = 0
    with ThreadPoolExecutor(max_workers=max(1, spec.parallel)) as pool:
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < max(1, spec.parallel):
                if not budget.reserve():
                    stopped = len(queue)
                    log(f"budget: ${budget.spent:.2f} spent, ${budget.reserved:.2f} in flight; {stopped} runs not started")
                    queue = []
                    break
                p = queue.pop(0)
                pending[pool.submit(one, p)] = p
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                p = pending.pop(fut)
                row = fut.result()
                budget.settle(row.get("cost") or 0.0)
                with lock:
                    rows.append(row)
                    with results_path.open("a") as f:
                        f.write(json.dumps(row, default=str) + "\n")
                    write_harbor_index(batch, rows)
                part = "-" if row.get("partial") is None else f"{100 * row['partial']:.0f}%"
                log(f"  {p['id']}: {'ok' if row.get('success') else 'FAIL'} {row.get('outcome')} partial {part} "
                    f"${float(row.get('cost') or 0):.2f} (spent ${budget.spent:.2f})")  # fmt: skip
    if stopped:
        (batch / "not_started.json").write_text(json.dumps([p["id"] for p in todo if p["id"] not in {r["id"] for r in rows}], indent=1))
    return rows


def new_batch(spec: Spec, root: Path | None = None) -> Path:
    batch = (root or REPO / "runs" / "bench") / f"{dt.datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{spec.name}"
    batch.mkdir(parents=True, exist_ok=True)
    if spec.source:
        shutil.copy(spec.source, batch / "spec.yaml")
    return batch


def write_report(batch: Path, rows: list[dict], spec: Spec, extra_notes=()) -> Path:
    spent = sum(float(r.get("cost") or 0) for r in rows)
    notes = [spec.describe(), f"spent ${spent:.2f} of ${spec.max_total_cost:.2f}", *extra_notes]
    md, js = metrics.report(rows, f"Benchmark {spec.name} ({batch.name})", spec.pass_k, notes)
    (batch / "report.md").write_text(md)
    (batch / "report.json").write_text(json.dumps(js, indent=1, default=str))
    return batch / "report.md"
