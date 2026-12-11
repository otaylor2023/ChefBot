"""The RoboCasa cooking benchmark (chefbot/bench): run a spec, check it for free first, re-score past runs.

    python -m chefbot.scripts.bench run chefbot/bench/specs/smoke.yaml --dry-run     # free: scenes, reach, cost
    python -m chefbot.scripts.bench run chefbot/bench/specs/smoke.yaml               # paid: the LLM agent runs
    python -m chefbot.scripts.bench run SPEC --resume runs/bench/<batch>              # finish a batch
    python -m chefbot.scripts.bench rescore runs/midterm runs/evals --env robocasa   # free: past runs, partial credit
    python -m chefbot.scripts.bench report runs/bench/<batch>                         # the report again

run: --max-total-cost and --per-run-cost override the spec's; --only-valid DRYRUN.json skips the scenes a dry run
found invalid (a run's dry run writes dryrun.json in its batch); --yes skips the question before paying.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chefbot.bench import metrics, runner
from chefbot.bench.spec import Spec
from chefbot.bench.variants import REPO, split_of


def dry_run(spec: Spec, batch: Path, planned: list[dict], parallel: int, log=print) -> dict:
    """Build every scene of the spec (each variant job at each seed, in its own process), check it, estimate the cost."""
    scenes: dict[str, list[int]] = {}
    for p in planned:
        seeds = scenes.setdefault(p["task_file"], [])
        if p["seed"] not in seeds:
            seeds.append(p["seed"])

    def check(task_file: str) -> list[dict]:  # a variant's seeds one after another: they share its map cache
        out = []
        for seed in scenes[task_file]:
            proc = subprocess.run([sys.executable, "-m", "chefbot.bench.scenes", task_file, "--seed", str(seed)], cwd=REPO,
                                  capture_output=True, text=True)  # fmt: skip
            try:
                out.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            except (IndexError, json.JSONDecodeError):
                out.append({"task_file": task_file, "seed": seed, "valid": False,
                            "problems": [f"check crashed: {(proc.stderr or '?').strip().splitlines()[-1:]}"]})  # fmt: skip
            r = out[-1]
            log(f"  {Path(task_file).stem} s{seed}: {'valid' if r.get('valid') else 'INVALID ' + '; '.join(r.get('problems', []))}"
                f" ({r.get('seconds', '?')}s)")  # fmt: skip
        if len(out) > 1:  # the map is cached per variant and kitchen, not per seed: the fixtures must not move with it
            first = out[0].get("fixtures")
            for r in out[1:]:
                if first and r.get("fixtures") and r["fixtures"] != first:
                    r["valid"] = False
                    r.setdefault("problems", []).append("fixtures differ from seed %d's: the cached map would be wrong" % out[0]["seed"])
        return out

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        checks = [c for cs in pool.map(check, list(scenes)) for c in cs]
    by_file = {}
    for c in checks:
        by_file.setdefault(c.get("task_file"), []).append(c)
    invalid_ids = []
    for p in planned:
        cs = [c for c in by_file.get(p["task_file"], []) if c.get("seed") == p["seed"]]
        p["scene_valid"] = bool(cs) and all(c.get("valid") for c in cs)
        if not p["scene_valid"]:
            invalid_ids.append(p["id"])
    flags = sorted({f for p in planned for f in runner.run_flags(spec, p["item"], batch / "runs", None)})
    bad_flags = runner.unknown_flags(flags)
    est = runner.cost_estimate(spec, [p for p in planned if p["scene_valid"]])
    est_all = runner.cost_estimate(spec, planned)
    return {"checks": checks, "invalid_runs": invalid_ids, "unknown_flags": bad_flags, "estimate_valid_runs": est,
            "estimate_all_runs": est_all}  # fmt: skip


def dry_run_markdown(spec: Spec, planned: list[dict], d: dict) -> str:
    lines = [f"# Dry run: {spec.name}", "", spec.describe(), ""]
    lines += ["| recipe | scene | layout/style (split) | seed | valid | objects reachable | burners reachable | problems |",
              "|---|---|---|---|---|---|---|---|"]
    seen = set()
    for p in planned:
        key = (p["task_file"], p["seed"])
        if key in seen:
            continue
        seen.add(key)
        c = next((c for c in d["checks"] if c.get("task_file") == p["task_file"] and c.get("seed") == p["seed"]), {})
        objs = c.get("objects") or []
        lines.append(f"| {p['job']} | {p['scene']} | {p['layout']}/{p['style']} ({split_of(p['layout'])}) | {p['seed']} | "
                     f"{'yes' if c.get('valid') else 'NO'} | {sum(o['reachable'] for o in objs)}/{len(objs)} | "
                     f"{c.get('burners_reachable', 0)}/{c.get('burners', 0)} | {'; '.join(c.get('problems', []))[:160]} |")  # fmt: skip
    e, a = d["estimate_valid_runs"], d["estimate_all_runs"]
    lines += ["", f"- runs: {len(planned)} planned, {len(planned) - len(d['invalid_runs'])} on valid scenes",
              f"- cost (valid runs): expected ${e['expected']:.2f}, worst case ${e['worst_case']:.2f} (every run at its "
              f"${spec.per_run_cost:.2f} cap); budget ${spec.max_total_cost:.2f}",
              f"- cost (all runs): expected ${a['expected']:.2f}, worst case ${a['worst_case']:.2f}",
              f"- from {e['past_runs']} past RoboCasa runs: mean ${e['mean_past_run']:.2f}, max ${e['max_past_run']:.2f}; "
              "runs in kitchens a job never ran in x1.25",
              f"- run_agent flags not known here: {', '.join(d['unknown_flags']) or 'none'}"]  # fmt: skip
    for job, j in e["per_job"].items():
        lines.append(f"  - {job}: {j['runs']} runs x ${j['mean_past']:.2f} ({j['from']}, {j['past_runs']}) = ${j['expected']:.2f}")
    return "\n".join(lines) + "\n"


def cmd_run(a) -> int:
    spec = Spec.load(a.spec)
    if a.max_total_cost is not None:
        spec.max_total_cost = a.max_total_cost
    if a.per_run_cost is not None:
        spec.per_run_cost = a.per_run_cost
    if a.parallel is not None:
        spec.parallel = a.parallel
    batch = a.resume or runner.new_batch(spec)
    planned = runner.plan(spec, batch)
    print(spec.describe())
    print(f"batch: {batch}")
    if a.dry_run:
        d = dry_run(spec, batch, planned, a.check_parallel)
        (batch / "dryrun.json").write_text(json.dumps({**d, "runs": [{k: v for k, v in p.items() if k != "item"} for p in planned]},
                                                      indent=1, default=str))  # fmt: skip
        md = dry_run_markdown(spec, planned, d)
        (batch / "dryrun.md").write_text(md)
        print(md)
        print(f"dry run: {batch / 'dryrun.md'}")
        return 0 if not d["unknown_flags"] else 2
    if a.only_valid:
        valid = {r["id"]: r.get("scene_valid") for r in json.loads(Path(a.only_valid).read_text())["runs"]}
        skipped = [p["id"] for p in planned if valid.get(p["id"]) is False]
        planned = [p for p in planned if valid.get(p["id"]) is not False]
        print(f"--only-valid: {len(skipped)} runs on invalid scenes left out")
    bad = runner.unknown_flags(sorted({f for p in planned for f in runner.run_flags(spec, p["item"], batch / "runs", None)}))
    if bad:
        print(f"run_agent does not take {bad} here: not running")
        return 2
    est = runner.cost_estimate(spec, planned)
    print(f"{len(planned)} runs: expected ${est['expected']:.2f}, worst case ${est['worst_case']:.2f}, hard cap ${spec.max_total_cost:.2f}")
    if not a.yes and sys.stdin.isatty():
        if input("run them (this calls the paid LLM)? [y/N] ").strip().lower() != "y":
            return 1
    (batch / "plan.json").write_text(json.dumps({"estimate": est, "runs": [{k: v for k, v in p.items() if k != "item"} for p in planned]},
                                                indent=1, default=str))  # fmt: skip
    rows = runner.execute(spec, batch, planned)
    report = runner.write_report(batch, rows, spec)
    print(report.read_text())
    print(f"report: {report}\nharbor: {batch / 'harbor' / 'index.md'}")
    return 0


def cmd_rescore(a) -> int:
    rows = metrics.rescore_tree(a.roots, env=a.env, include_explore=a.include_explore)
    if a.write_scores:  # only into folders you own: never into the user's past runs
        for r in rows:
            if "outcome" in r:
                metrics.write_score(Path(r["run_dir"]), r)
    differs = [r for r in rows if r.get("rescore_differs")]
    notes = [f"re-scored {len(rows)} past runs under {', '.join(map(str, a.roots))} with today's success rules (free)",
             f"{len(differs)} runs where today's rules disagree with what was recorded"]  # fmt: skip
    md, js = metrics.report(rows, a.title, tuple(a.pass_k), notes)
    print(md)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "report.md").write_text(md)
        (a.out / "report.json").write_text(json.dumps(js, indent=1, default=str))
        print(f"written to {a.out}")
    return 0


def cmd_report(a) -> int:
    batch = a.batch
    rows = [json.loads(l) for l in (batch / "results.jsonl").read_text().splitlines() if l.strip()]
    spec = Spec.load(batch / "spec.yaml") if (batch / "spec.yaml").exists() else None
    if spec is None:
        md, js = metrics.report(rows, f"Benchmark {batch.name}", (1,))
        (batch / "report.md").write_text(md)
        print(md)
        return 0
    runner.write_harbor_index(batch, rows)
    print(runner.write_report(batch, rows, spec).read_text())
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a spec (or --dry-run it)")
    r.add_argument("spec", type=Path)
    r.add_argument("--dry-run", action="store_true", help="free: build and check every scene, estimate the cost")
    r.add_argument("--max-total-cost", type=float, help="USD, hard cap on the batch (default: the spec's)")
    r.add_argument("--per-run-cost", type=float, help="USD, cap per run (default: the spec's)")
    r.add_argument("--parallel", type=int, help="runs at once (default: the spec's)")
    r.add_argument("--check-parallel", type=int, default=3, help="dry run: scene checks at once")
    r.add_argument("--resume", type=Path, help="a batch folder to finish (its results.jsonl runs are skipped)")
    r.add_argument("--only-valid", type=Path, help="a dryrun.json: leave out the runs on scenes it found invalid")
    r.add_argument("--yes", action="store_true", help="do not ask before the paid runs")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("rescore", help="re-score past runs (free)")
    s.add_argument("roots", type=Path, nargs="+")
    s.add_argument("--env", choices=["robocasa", "symbolic"], help="only runs in this env")
    s.add_argument("--include-explore", action="store_true")
    s.add_argument("--pass-k", type=int, nargs="*", default=[1])
    s.add_argument("--title", default="Past runs, re-scored")
    s.add_argument("--out", type=Path, help="write report.md and report.json here")
    s.add_argument("--write-scores", action="store_true", help="also write each run's score.json (for the viewer) into its folder")
    s.set_defaults(fn=cmd_rescore)
    p = sub.add_parser("report", help="the report of a batch again")
    p.add_argument("batch", type=Path)
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
