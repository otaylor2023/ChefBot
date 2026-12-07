"""Repeated fresh model extraction of the same page: what changes between runs, beyond "the schema validated".

For N extractions of one page (RecipeCandidate with .ir from the model) this measures agreement on:
  ingredients     the IR ingredient names (normalized), and whether each is optional
  quantities      the IR quantity_raw per ingredient, and the step input fractions (how much of it each step uses)
  dependencies    the step ordering edges, compared as verb->verb pairs (step ids differ between runs)
  unknowns        unresolved / ambiguity codes the extraction reported
  operations      the multiset of step verbs (what a cook or robot would have to do)
  eligibility     the final label of the normal checks, per capability profile, same kitchen and request
Each is reported as: identical across all runs (yes/no), and the mean pairwise Jaccard (1.0 = identical).

Offline scoring only; the calls are made by `run_repeats`, which needs approval (it spends money).
"""
from __future__ import annotations
from itertools import combinations
from recipe_ir.choose import normalize_name
from .contracts import RecipeCandidate


def _jac(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _mean_pairwise(sets: list[set]) -> float:
    pairs = list(combinations(sets, 2))
    return round(sum(_jac(a, b) for a, b in pairs) / len(pairs), 3) if pairs else 1.0


def features(c: RecipeCandidate) -> dict[str, set]:
    ir = c.ir or {}
    ings = {i["id"]: normalize_name(i["name"]) or i["name"].lower() for i in ir.get("ingredients", [])}
    steps = {s["id"]: s for s in ir.get("steps", [])}
    verb = {sid: s["verb"] for sid, s in steps.items()}
    ops = [s["verb"] for s in ir.get("steps", [])]
    return {
        "ingredients": {(n, bool(i.get("optional"))) for i, n in ((i, ings[i["id"]]) for i in ir.get("ingredients", []))},
        "quantities": {(ings[i["id"]], (i.get("quantity_raw") or "").strip().lower()) for i in ir.get("ingredients", [])}
                      | {(ings.get(inp["ref"], "step-output"), verb[sid], inp.get("fraction"))
                         for sid, s in steps.items() for inp in s.get("inputs", []) if inp["ref"] in ings},
        "dependencies": {(verb.get(a, a), verb.get(b, b)) for a, b in c.edges},
        "unknowns": {u.split(":")[1] if u.startswith("ir:") else u for u in c.unknowns}
                    | {a.strip().lower()[:60] for a in ir.get("ambiguities", [])},
        "operations": {(v, ops[:i].count(v)) for i, v in enumerate(ops)},
    }


def compare(runs: list[RecipeCandidate], labels: dict[str, list[str]] | None = None) -> dict:
    """runs: N extractions of one page. labels: {profile: [final label of run 1..N]} from the normal checks."""
    valid = [r for r in runs if r.ir]
    out = {"runs": len(runs), "ir_valid": len(valid), "ir_status": [r.ir_status for r in runs]}
    feats = [features(r) for r in valid]
    for k in ("ingredients", "quantities", "dependencies", "unknowns", "operations"):
        sets = [f[k] for f in feats]
        out[k] = {"identical": len({frozenset(s) for s in sets}) <= 1, "mean_jaccard": _mean_pairwise(sets),
                  "sizes": [len(s) for s in sets]}
        if sets:
            common = set.intersection(*sets)
            out[k]["varying_examples"] = [str(x) for x in sorted(set.union(*sets) - common, key=str)[:6]]
    out["eligibility"] = {p: {"labels": ls, "identical": len(set(ls)) <= 1} for p, ls in (labels or {}).items()}
    return out
