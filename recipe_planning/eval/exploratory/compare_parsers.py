"""Compare saved interpretation results on the same cases (offline). Strict = the original labels' scorer;
phrase-aware = explore.relax (same relaxation for every arm). Clear and ambiguous (amb) cases are separate.
    ~/.venvs/recipe_agent/bin/python eval/exploratory/compare_parsers.py"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from recipe_agent import explore as E   # noqa: E402
R = HERE / "results"
SETS = {"suite (100; rules debugged on these)": ("eval/exploratory/cases_v1.yaml", ["run1", "postfix_v2", "model_v1_raw", "model_v1_validated", "model_v1_floored"]),
        "fresh-1 (20)": ("eval/exploratory/fresh_v1.yaml", ["fresh1", "fresh1_c", "model_fresh1_raw", "model_fresh1_validated", "model_fresh1_floored"]),
        "fresh-2 (10)": ("eval/exploratory/fresh_v2.yaml", ["fresh2", "fresh2_after", "model_fresh2_raw", "model_fresh2_validated", "model_fresh2_floored"])}
ARMS = ["rules, before fixes", "rules, after fixes*", "model raw", "model + validation", "model + validation + rule floor"]
summary = {}
for name, (cf, tags) in SETS.items():
    E.use_cases(cf); cases = {c["id"]: c for c in E.load_cases()}
    amb = {i for i, c in cases.items() if c.get("amb")}
    print(f"\n=== {name}   (clear {len(cases) - len(amb)}, ambiguous {len(amb)})")
    print(f"{'arm':34s} | strict exact / critical (clear) | phrase-aware exact / critical (clear) | ambiguous: phrase-aware exact / critical")
    for arm, t in zip(ARMS, tags):
        rows = {r["id"]: r for r in json.loads((R / t / "interpret.json").read_text())["rows"]}
        rel = {i: E.relax(r, cases[i]) for i, r in rows.items()}
        cl = [i for i in rows if i not in amb]; ab = [i for i in rows if i in amb]
        f = lambda d, ids, k: sum(1 for i in ids if d[i][k])
        line = (f"{arm:34s} | {f(rows, cl, 'exact'):3d} / {f(rows, cl, 'critical'):2d}"
                f"{'':22s}| {f(rel, cl, 'exact'):3d} / {f(rel, cl, 'critical'):2d}{'':28s}| {f(rel, ab, 'exact'):2d} / {f(rel, ab, 'critical'):2d}")
        print(line)
        summary.setdefault(name, {})[arm] = {"critical_ids_phrase_aware": [i for i in cl if rel[i]["critical"]],
                                             "amb_critical": [i for i in ab if rel[i]["critical"]]}
print("\n* after fixes = the rule parser debugged on these very cases (regression, not generalization)")
for name, arms in summary.items():
    for arm in ARMS[2:]:
        print(name[:12], arm, "critical:", arms[arm]["critical_ids_phrase_aware"], "| amb critical:", arms[arm]["amb_critical"])
(R / "parser_comparison.json").write_text(json.dumps(summary, indent=1))
