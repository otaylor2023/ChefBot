"""Offline, on RECORDED candidates (no search, no fetch, no model): separate two questions.

  A  Understanding + relevance with the kitchen ASSUMED to have every ingredient, tool and capability.
     Only the request's own checks count: dietary rules (always active), hard request constraints (time, exclusions,
     cuisine/dish when hard) and readability. A recipe "fits A" when those all pass.
  B  Blockers under the ACTUAL kitchen (fixtures/kitchens/home_v1.json, home_cook profile): the full checks.

Relevance (automatic, conservative): the recipe matches at least one thing the person asked for in their own words:
a typed soft dish/cuisine/protein/ingredient preference, or a dish/style word (intent_words) in the title. Requests
with nothing specific ("what's for dinner") are "open": relevance is not judged automatically for them.

    ~/.venvs/recipe_agent/bin/python eval/exploratory/two_conditions.py run1 [run2 ...]
"""
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from recipe_agent import explore                                   # noqa: E402
from recipe_agent.capability import load_profile                    # noqa: E402
from recipe_agent.checks import evaluate_with_variants              # noqa: E402
from recipe_agent.contracts import RecipeCandidate                  # noqa: E402
from recipe_agent.request import intent_words, requested_equipment  # noqa: E402
from recipe_agent.snapshot import load_snapshot                     # noqa: E402

CASEFILES = {"run1": "eval/exploratory/cases_v1.yaml", "run2": "eval/exploratory/fresh_v1.yaml",
             "run2b": "eval/exploratory/fresh_v2.yaml"}


def condition_a(rec) -> str:
    d = rec.dimensions
    if d["dietary"] == "fail" or d["request"] == "fail":
        return "excluded"
    if d["extraction"] == "unknown":
        return "unreadable"
    if d["dietary"] == "unknown" or d["request"] == "unknown":
        return "unresolved"
    return "fits"


def condition_b(rec) -> str:
    fails = [b for b in rec.blockers if b.verdict == "fail"]
    if rec.label == "eligible":
        return "eligible"
    if rec.label == "missing_ingredients" and len(fails) <= 2 and all(b.dimension == "inventory" for b in fails) \
            and not any(b.verdict == "unknown" for b in rec.blockers):
        return "conditional (missing 1-2 items)"
    return {"missing_ingredients": "missing 3+ items or unknown amounts", "needs_assistance": "needs equipment/help",
            "needs_clarification": "unresolved facts", "excluded": "excluded"}[rec.label]


def unknown_kind(expl: str) -> str:
    if "no conversion between these units" in expl:
        return "unit conversion unknown"
    if "not in the reviewed food list" in expl:
        return "ingredient not in reviewed diet list"
    if "state of" in expl and "unknown" in expl:
        return "kitchen item state unknown"
    if "total time not stated" in expl:
        return "time not stated"
    if "no ingredient list" in expl or "no instructions" in expl or "not interpretable" in expl:
        return "page not readable"
    return "other"


def run(tag: str):
    explore.use_cases(CASEFILES.get(tag.split("_")[0], CASEFILES["run1"]))
    cases = {c["id"]: c for c in explore.load_cases()}
    snap = load_snapshot(ROOT / "fixtures/kitchens/home_v1.json")
    prof = load_profile("home_cook")
    rows = [json.loads(l) for l in (HERE / "results" / tag / "live.jsonl").read_text().splitlines()]
    out, unk, alt_miss = [], collections.Counter(), 0
    for row in rows:
        if not row.get("run_dir"):
            continue
        res = json.loads((ROOT / row["run_dir"] / "result.json").read_text())
        req = explore.build_request(cases[row["id"]])
        wants = bool([c for c in req.soft() if c.kind in ("dish", "cuisine", "protein", "require_ingredient")]
                     or intent_words(req) or requested_equipment(req)
                     or [c for c in req.hard() if c.kind in ("dish", "cuisine", "protein")])
        per = []
        for v in res["candidates"].values():
            cand = RecipeCandidate.model_validate(v)
            r = evaluate_with_variants(cand, req, snap, prof)
            rel = None if not wants else bool([m for m in r.preference["matched"] if not m.startswith("variety")])
            for k in {unknown_kind(b.explanation) for b in r.blockers if b.verdict == "unknown"}:
                unk[k] += 1                                  # per candidate, not per step
            alt_miss += sum(1 for b in r.blockers if b.dimension == "inventory" and b.verdict == "fail"
                            and re.search(r"\(or |\bor\b|such as", b.explanation))
            per.append({"title": r.title, "url": r.url, "A": condition_a(r), "B": condition_b(r), "relevant": rel})
        fitsA = [p for p in per if p["A"] == "fits"]
        out.append({"id": row["id"], "cat": row["cat"], "turns": row["turns"], "open": not wants, "n": len(per),
                    "readable": sum(p["A"] != "unreadable" for p in per),
                    "A_fits": len(fitsA), "A_fits_relevant": sum(1 for p in fitsA if p["relevant"]),
                    "A_unresolved": sum(p["A"] == "unresolved" for p in per),
                    "B": dict(collections.Counter(p["B"] for p in per)),
                    "B_conditional_relevant": sum(1 for p in per if p["B"].startswith("conditional") and p["relevant"] is not False),
                    "examples_A": [p["title"] for p in fitsA if p["relevant"] is not False][:3]})
    d = HERE / "results" / tag
    (d / "two_conditions.json").write_text(json.dumps({"rows": out, "unknown_kinds": unk, "alt_phrased_missing": alt_miss}, indent=1))
    spec = [r for r in out if not r["open"]]
    print(f"== {tag}: {len(out)} cases with recorded candidates ({len(spec)} specific, {len(out) - len(spec)} open)")
    print(f"A (assumed kitchen): specific cases with >=1 RELEVANT recipe that fits diet+request: "
          f"{sum(r['A_fits_relevant'] > 0 for r in spec)}/{len(spec)}; open cases with >=1 fitting recipe: "
          f"{sum(r['A_fits'] > 0 for r in out if r['open'])}/{len(out) - len(spec)}")
    tb = collections.Counter(k for r in out for k, v in r["B"].items() for _ in range(v))
    print("B (actual kitchen) candidate outcomes:", dict(tb.most_common()))
    print(f"B: cases with >=1 eligible: {sum(r['B'].get('eligible', 0) > 0 for r in out)}; with >=1 relevant-or-open "
          f"conditional (missing 1-2 items): {sum(r['B_conditional_relevant'] > 0 for r in out)}")
    print("candidates with an unknown, by kind:", dict(unk.most_common()), "| inventory 'missing' lines that offer an alternative:", alt_miss)
    by = collections.defaultdict(list)
    for r in out:
        by[r["cat"]].append(r)
    for c, v in by.items():
        sp = [r for r in v if not r["open"]]
        print(f"  {c:9s} cases {len(v):2d} | A relevant-fit {sum(r['A_fits_relevant'] > 0 for r in sp)}/{len(sp)} specific, "
              f"open-fit {sum(r['A_fits'] > 0 for r in v if r['open'])}/{len(v) - len(sp)} | B eligible "
              f"{sum(r['B'].get('eligible', 0) > 0 for r in v)} conditional {sum(r['B_conditional_relevant'] > 0 for r in v)}")
    return out


if __name__ == "__main__":
    for t in sys.argv[1:] or ["run1"]:
        run(t)
