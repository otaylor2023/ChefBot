"""Offline request-understanding trace (no network, no model): for each saved exploratory request,
parsed request -> generated query (current planner) -> queries actually run in run1 (incl. revisions) -> ranking of
run1's RECORDED candidates under the current parse. Also measures which content words of the request reach no slot
(constraint, unchecked wish, recent meal, query term): the information the closed-vocabulary rule parser drops.

    ~/.venvs/recipe_agent/bin/python eval/exploratory/trace_understanding.py
Writes results/understanding_trace/trace.json and prints a summary.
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
from recipe_agent.agent import QueryPlanner, _rank                  # noqa: E402
from recipe_agent.checks import evaluate_with_variants              # noqa: E402
from recipe_agent.capability import load_profile                    # noqa: E402
from recipe_agent.contracts import RecipeCandidate                  # noqa: E402
from recipe_agent.snapshot import load_snapshot                     # noqa: E402

STOP = set("""a an the i im i'm we our my me you your it its is are was were be been to of for and or but so if in on at
with without some something anything any what whats what's should make can could would want need have has had got
get just like maybe please pls tonight today tomorrow week this that these those there no not dont don't also
actually wait hmm ok okay really very too much more less quick easy dinner lunch breakfast supper dessert snack meal
food idea ideas help decide two three four five six people us them him her he she they for kids kid guest guests friend
friends wife husband son daughter mom dad roommate family one again still though lol yesterday last night ate eat eating
had having been lately cook cooking cooked minutes min hour hours under than all only out up use left over leftover
time fine sure thing things stuff around about bit lot""".split())


def words(t):
    return [w for w in re.findall(r"[a-z][a-z'-]+", t.lower()) if w not in STOP and len(w) > 2]


def slots(req, queries):
    s = []
    s += [c.value.replace("_", " ") for c in req.constraints]
    s += [u.text for u in req.unsupported]
    s += [m.text for m in req.recent_meals or []] + [m.source_text or "" for m in req.recent_meals or []]
    if req.variety:
        s += list(req.variety.avoid)
    s += [" ".join(q.terms) for q in queries]
    return " ".join(s).lower()


def main():
    cases = explore.load_cases()
    snap = load_snapshot(ROOT / "fixtures" / "kitchens" / "home_v1.json")
    prof = load_profile("home_cook")
    run1 = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "results/run1/live.jsonl").read_text().splitlines()}
    out, lost_all = [], collections.Counter()
    for c in cases:
        req = explore.build_request(c)
        qs = QueryPlanner().initial(req)
        text = " ".join(c["turns"])
        sl = slots(req, qs)
        lost = [w for w in dict.fromkeys(words(text)) if w.rstrip("s") not in sl and w not in sl]
        lost_all.update(lost)
        row = {"id": c["id"], "cat": c["cat"], "turns": c["turns"], "amb": c.get("amb"),
               "expected": {k: c[k] for k in ("hard", "soft", "unsupported", "recent", "variety", "clarify", "must_not",
                                              "servings", "either", "tolerated") if k in c},
               "parsed": {"constraints": [f"{x.force}:{x.kind}={x.value}" for x in req.constraints],
                          "unchecked": [f"{u.force}:{u.text}" for u in req.unsupported],
                          "recent": [m.text for m in req.recent_meals or []],
                          "variety": req.variety.model_dump() if req.variety else None,
                          "meal": req.meal, "servings": req.servings,
                          "clarify": [q.question for q in req.clarifications if q.blocking]},
               "query_now": [q.text() for q in qs], "lost_words": lost}
        r1 = run1.get(c["id"])
        if r1 and r1.get("run_dir") and (ROOT / r1["run_dir"] / "result.json").exists():
            res = json.loads((ROOT / r1["run_dir"] / "result.json").read_text())
            row["queries_run1"] = r1.get("queries")
            cands = [RecipeCandidate.model_validate(v) for v in res["candidates"].values()]
            recs = [evaluate_with_variants(x, req, snap, prof) for x in cands]
            row["top_now_on_run1_candidates"] = [
                {"title": r.title, "label": r.label, "pref": r.preference["score"], "missed": r.preference["missed"]}
                for r in _rank(recs)[:3]]
            row["best_pref_rank"] = next((i for i, r in enumerate(_rank(recs)) if r.preference["score"] ==
                                          max(x.preference["score"] for x in recs)), None) if recs else None
        out.append(row)
    d = HERE / "results" / "understanding_trace"
    d.mkdir(parents=True, exist_ok=True)
    (d / "trace.json").write_text(json.dumps(out, indent=1))
    n_lost = sum(bool(r["lost_words"]) for r in out)
    print(f"{len(out)} cases; cases with >=1 content word in no slot and no query: {n_lost}")
    print("most-lost words:", lost_all.most_common(40))
    buried = [r for r in out if r.get("best_pref_rank") not in (None, 0)]
    print(f"cases where the best preference match among recorded candidates is NOT ranked first: {len(buried)}",
          [(r["id"], r["best_pref_rank"]) for r in buried][:30])
    return out


if __name__ == "__main__":
    main()
