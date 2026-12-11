"""Same recipe, same request, same checks, three controlled kitchen snapshots (no search, no model calls):
  sufficient     every ingredient present; two explicit unit facts (soy sauce ml->g, spring onion bunch->count)
  missing_egg    identical except no eggs (a required ingredient)
  no_unit_facts  identical to sufficient but without the unit facts (the checker must not guess a conversion)
Recipe: 'Egg Fried Rice' from the fresh-3 live run L06 (Recipe IR extracted live, valid). Request: L06's parsed request.

    ~/.venvs/recipe_agent/bin/python eval/exploratory/two_snapshots.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from recipe_agent.capability import load_profile                       # noqa: E402
from recipe_agent.contracts import MealRequest, RecipeCandidate, Recommendation  # noqa: E402
from recipe_agent.handoff import build_handoff                          # noqa: E402
from recipe_agent.snapshot import load_snapshot                         # noqa: E402

RUN = ROOT / "runs" / "demo" / "fresh3_L06"
CID = "r_d1ff7440"


def main():
    r = json.loads((RUN / "result.json").read_text())
    req = MealRequest.model_validate(r["request"])
    cand = RecipeCandidate.model_validate(r["candidates"][CID])
    orig = Recommendation.model_validate(next(x for x in r["recommendations"] if x["candidate_id"] == CID))
    prof = load_profile("home_cook")
    out = {"recipe": {"title": cand.title, "url": cand.url, "ir_status": cand.ir_status, "servings": cand.servings},
           "request": {"turns": json.loads((ROOT / "eval/exploratory/results/fresh3/live.jsonl").read_text().splitlines()[5])["turns"],
                       "servings": req.servings, "constraints": [(c.kind, c.value, c.force) for c in req.constraints]},
           "snapshots": {}}
    for name in ("sufficient", "missing_egg", "no_unit_facts"):
        snap = load_snapshot(ROOT / "fixtures" / "kitchens" / "two_snapshots" / f"{name}.json")
        h = build_handoff(r["run_id"], cand, orig, req, snap, prof)
        inv = [(x["source_line"], x["kitchen"], x["kitchen_note"]) for x in h.requirements["ingredients"]]
        out["snapshots"][name] = {"eligibility": h.eligibility, "label": h.label, "recipe_ir": h.validation["recipe_ir"],
                                  "blockers": [b.explanation for b in h.remaining_blockers], "inventory": inv,
                                  "steps": len(h.steps), "dependency_source": h.dependency_source}
        (HERE / "results" / "two_snapshots").mkdir(parents=True, exist_ok=True)
        (HERE / "results" / "two_snapshots" / f"handoff_{name}.json").write_text(h.model_dump_json(indent=1))
    (HERE / "results" / "two_snapshots" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
