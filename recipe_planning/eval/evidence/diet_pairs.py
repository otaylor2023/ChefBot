"""Allergy and diet requirements, card by card: what the app said vs the independent label.

    ~/.venvs/recipe_agent/bin/python eval/evidence/diet_pairs.py <run dir> ... > eval/evidence/out/diet_pairs.json

For every shown card and every allergy/diet requirement of its case (the same pairs score_oracle counts), one row:
  {system, case, requirement, label: meets|violates|unknown, app: pass|fail|unknown|None, outcome}
Outcomes, from the user's side:
  correct_ok       label meets,    app pass            confirmed, and right
  caught           label violates, app fail            the problem was flagged on the card
  honest_unsure    label unknown,  app unknown/None    the page doesn't say, and the app didn't claim it
  cautious         label meets,    app unknown/None    fine in fact, shown as not confirmed
  wrong_reject     label meets or unknown, app fail    a recipe marked as breaking a rule it doesn't break
  shown_unflagged  label violates, app unknown/None    breaks the rule, shown without a warning
  false_ok         label violates or unknown, app pass the app said OK where it isn't (or can't be known)
Uses the scorer's own label lookup and app-status mapping, so these rows add up to the checks in scores.json.
"""
import json
import sys
from pathlib import Path

from recipe_agent import campaign as C

DIET = {"vegan": "Vegan", "no_peanut": "Peanut allergy", "vegetarian": "Vegetarian", "vegetarian_step2": "Vegetarian",
        "dairy_free_step2": "Dairy-free", "halal": "Halal"}


def system(man):
    if man["arm"] == "baseline":
        return "baseline"
    return "deepseek" if "deepseek" in str(man.get("agent_model") or "") else "haiku"


def outcome(lv, app):
    if app == "pass":
        return "correct_ok" if lv == "meets" else "false_ok"
    if app == "fail":
        return "caught" if lv == "violates" else "wrong_reject"
    return {"meets": "cautious", "violates": "shown_unflagged", "unknown": "honest_unsure"}[lv]


def main(dirs):
    labels = C.oracle_labels()
    cases = {c["id"]: c for c in C.load_set("fresh")["cases"]}
    rows = []
    for d in map(Path, dirs):
        if "INVALID" in d.name or not (d / "records.jsonl").exists():
            continue
        man = json.loads((d / "manifest.json").read_text())
        for rec in map(json.loads, filter(None, (d / "records.jsonl").read_text().splitlines())):
            case = cases.get(rec["case_id"])
            if not case or not case.get("oracle") or "RECIPE_MODEL_BUDGET_USD" in json.dumps(rec):
                continue
            o = case["oracle"]
            lab = labels.get(o.get("labels", case["id"])) or {"recipes": {}}
            for st, spec in (o.get("steps") or {}).items():
                res = C._res(rec, int(st))
                for card in res.get("cards", []):
                    v = lab["recipes"].get(card.get("url")) or {}
                    for r in spec.get("requires") or []:
                        if r not in DIET or v.get(r) not in ("meets", "violates", "unknown"):
                            continue
                        app = C._app_status(card, res, spec["map"][r]) if r in (spec.get("map") or {}) else None
                        rows.append({"system": system(man), "case": case["id"], "rep": rec["rep"], "step": int(st),
                                     "requirement": DIET[r], "recipe": card.get("title"), "url": card.get("url"),
                                     "label": v[r], "app": app, "outcome": outcome(v[r], app)})
    print(json.dumps(rows, indent=0, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
