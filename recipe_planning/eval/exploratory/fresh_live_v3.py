"""Fresh-3 live set. MODEL-ENABLED arm (live): model parse + validation + rule floor -> Brave -> ingestion -> Recipe IR
on the top 3 -> checks -> ranking -> selection/handoff (demo_pipeline.run, the app's code path). Brave searches are
capped (default 48) across the whole set.
BASELINE arm (offline, no searches): the rule parser's interpretation of the same requests, and the rule-parsed
request re-checked against the SAME recorded candidates. The baseline's own retrieval is not run (it would need its
own searches); that limitation is stated in every summary.

    ~/.venvs/recipe_agent/bin/python eval/exploratory/fresh_live_v3.py [--cap 48]
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import demo_pipeline as D                                         # noqa: E402  (loads .env)
from recipe_agent import explore as E                             # noqa: E402
from recipe_agent import model_budget                              # noqa: E402
from recipe_agent.agent import recheck_candidates                  # noqa: E402
from recipe_agent.capability import load_profile                   # noqa: E402
from recipe_agent.contracts import MealRequest                     # noqa: E402
from recipe_agent.snapshot import load_snapshot                    # noqa: E402

OUT = HERE / "results" / "fresh3"


def outcome_stats(recs, cands, rel):
    readable = [r for r in recs if cands[r["candidate_id"]].get("ingredients") and not cands[r["candidate_id"]].get("extraction_errors")]
    relevant = [r for r in readable if rel and re.search(rel, r["title"], re.I)]
    fails = lambda r: [b for b in r["blockers"] if b["verdict"] == "fail"]
    cond = [r for r in readable if r["label"] == "missing_ingredients" and len(fails(r)) <= 2
            and all(b["dimension"] == "inventory" for b in fails(r)) and not any(b["verdict"] == "unknown" for b in r["blockers"])]
    unk = collections.Counter()
    for r in readable:
        for b in r["blockers"]:
            if b["verdict"] == "unknown":
                e = b["explanation"]
                unk["unit conversion" if "no conversion" in e else "diet list" if "reviewed food list" in e else
                    "time not stated" if "total time" in e else "state unknown" if "state of" in e else
                    "no amount stated" if "states no amount" in e else "other"] += 1
    top3 = recs[:3]
    return {"candidates": len(recs), "readable": len(readable),
            "relevant": None if not rel else len(relevant),
            "top3_relevant": None if not rel else sum(bool(re.search(rel, r["title"], re.I)) for r in top3),
            "eligible": sum(r["label"] == "eligible" for r in readable),
            "eligible_relevant": None if not rel else sum(r["label"] == "eligible" for r in relevant),
            "conditional_1_2_missing": len(cond),
            "conditional_relevant": None if not rel else sum(1 for r in cond if re.search(rel, r["title"], re.I)),
            "unresolved_candidates": sum(1 for r in readable if any(b["verdict"] == "unknown" for b in r["blockers"])),
            "unknown_kinds": dict(unk.most_common()), "labels": dict(collections.Counter(r["label"] for r in readable))}


def main(cap: int):
    E.use_cases("eval/exploratory/fresh_v3.yaml")
    cases = E.load_cases()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "live.jsonl"
    done = {json.loads(l)["id"] for l in f.read_text().splitlines()} if f.exists() else set()
    used = sum(json.loads(l)["model_arm"]["searches"] for l in f.read_text().splitlines()) if f.exists() else 0
    snap = load_snapshot(ROOT / "fixtures/kitchens/home_v1.json")
    prof = load_profile("home_cook")
    for c in cases:
        if c["id"] in done:
            continue
        if used + 4 > cap:
            print(f"stopping before {c['id']}: {used} Brave searches used, cap {cap}", flush=True)
            break
        spent0 = model_budget.spent_usd()
        try:
            s = D.run(c["turns"], f"fresh3_{c['id']}")
        except Exception as e:                       # a crash is a result
            row = {"id": c["id"], "cat": c["cat"], "turns": c["turns"], "crash": f"{type(e).__name__}: {e}"[:300],
                   "model_arm": {"searches": 0}}
            f.open("a").write(json.dumps(row) + "\n")
            print(c["id"], "CRASH", row["crash"], flush=True)
            continue
        rd = ROOT / "runs" / "demo" / f"fresh3_{c['id']}"
        r = json.loads((rd / "result.json").read_text())
        model_req = MealRequest.model_validate(r["request"])
        rules_req = E.build_request(c)
        it_model = E.relax(E.interpret_one(c, model_req), c)
        it_rules = E.relax(E.interpret_one(c, rules_req), c)
        base, _ = recheck_candidates(r, rules_req, snap, prof, run_dir=rd / "baseline_rules", run_id=f"fresh3_{c['id']}_rules")
        bres = json.loads((rd / "baseline_rules" / "result.json").read_text())
        searches = r["metrics"]["searches"]
        used += searches
        row = {"id": c["id"], "cat": c["cat"], "turns": c["turns"], "rel": c.get("rel"),
               "model_arm": {"searches": searches, "fetches": r["metrics"]["fetches"], "wall_s": s["wall_s"],
                             "model_cost_usd": round(model_budget.spent_usd() - spent0, 5), "parser": s["parser"],
                             "queries": s["queries"], "semantic": {k: (s["semantic"] or {}).get(k) for k in ("extracted", "cost_usd", "wall_s")},
                             "interpretation": {k: it_model[k] for k in ("exact", "critical")},
                             "interp_errors": {k: it_model[k] for k in ("missed_hard", "invented_hard", "missed_soft", "invented",
                                                                         "hard_unsupported_missed", "soft_unsupported_missed", "clarify",
                                                                         "variety", "recent_missed") if it_model.get(k)},
                             "outcomes": outcome_stats(r["recommendations"], r["candidates"], c.get("rel")),
                             "top": s["top"][:3], "selected": s["selected"], "handoff": s["handoff"],
                             "handoff_steps": s["handoff_steps"], "handoff_job": s["handoff_job"],
                             "next_steps": r["next_steps"][:2]},
               "baseline_rules_offline": {"note": "rule parser; checked on the model arm's candidates (own retrieval not run)",
                                          "interpretation": {k: it_rules[k] for k in ("exact", "critical")},
                                          "interp_errors": {k: it_rules[k] for k in ("missed_hard", "invented_hard", "missed_soft", "invented",
                                                                                      "hard_unsupported_missed", "soft_unsupported_missed",
                                                                                      "clarify", "variety", "recent_missed") if it_rules.get(k)},
                                          "first_query_it_would_send": [q.text() for q in __import__("recipe_agent.agent", fromlist=["QueryPlanner"]).QueryPlanner().initial(rules_req)],
                                          "outcomes": outcome_stats(bres["recommendations"], bres["candidates"], c.get("rel"))}}
        f.open("a").write(json.dumps(row) + "\n")
        m = row["model_arm"]
        print(c["id"], "searches", searches, "used", used, "| model $", m["model_cost_usd"], "| wall", m["wall_s"], "s | interp",
              m["interpretation"], "| outcomes", {k: m["outcomes"][k] for k in ("relevant", "eligible", "conditional_1_2_missing")}, flush=True)
    print("ledger:", model_budget.status())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=48)
    main(ap.parse_args().cap)
