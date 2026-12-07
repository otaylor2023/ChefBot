"""One request through the intended pipeline, the same code path the app uses:
model interpretation -> Brave discovery -> structured ingestion + checks -> Recipe IR on a shortlist -> checks ->
ranked options -> selection -> planning handoff. Then a recheck of the same candidates against the robot profile
(no search). Prints every model call with cost and latency, and the remaining blockers.

    ~/.venvs/recipe_agent/bin/python eval/exploratory/demo_pipeline.py "request" [--followup "..."] [--tag demo1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from recipe_agent.envfile import load_env  # noqa: E402
load_env()
from recipe_agent import model_budget                                   # noqa: E402
from recipe_agent.agent import Budget, recheck_candidates, run_agent     # noqa: E402
from recipe_agent.capability import load_profile                         # noqa: E402
from recipe_agent.contracts import MealRequest, RecipeCandidate, Recommendation  # noqa: E402
from recipe_agent.handoff import build_handoff                           # noqa: E402
from recipe_agent.llm import Interpreter                                  # noqa: E402
from recipe_agent.parsing import parse_conversation                      # noqa: E402
from recipe_agent.snapshot import load_snapshot                          # noqa: E402
from recipe_agent.web import LiveFetcher, Recorder, live_search_provider, make_live_search  # noqa: E402

IR_MODEL = "openrouter:anthropic/claude-haiku-5.5"
LIVE = dict(max_rounds=2, max_fetches=18, max_results=4, results_per_query=10)


def run(turns, tag, kitchen="home_v1", profile="home_cook", k=3, parser="model", shortlist=True):
    rd = ROOT / "runs" / "demo" / tag
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    spent0 = model_budget.spent_usd()
    req, info = parse_conversation(turns, parser=parser, record_dir=rd / "cache" / "parse")
    t_parse = time.perf_counter() - t0
    snap = load_snapshot(ROOT / "fixtures" / "kitchens" / f"{kitchen}.json")
    prof = load_profile(profile)
    rec = Recorder(make_live_search(), LiveFetcher(), rd / "cache")
    factory = (lambda record_dir: Interpreter(IR_MODEL, record_dir=record_dir)) if shortlist else None
    res, _ = run_agent(req, snap, prof, rec, rec, strategy="loop", budget=Budget(**LIVE), run_dir=rd,
                       run_id=f"demo_{tag}", parse_info=info, shortlist_extractor=factory, shortlist_k=k)
    t_search = time.perf_counter() - t0
    r = json.loads((rd / "result.json").read_text())
    recs = [Recommendation.model_validate(x) for x in r["recommendations"]]
    extracted = set((r.get("semantic") or {}).get("extracted") or [])
    # selection: the best-ranked candidate that has Recipe IR (full capability check); never a pre-screen-only one
    sel = next((x for x in recs if x.candidate_id in extracted and x.label != "excluded"), None)
    handoff = None
    if sel is not None:
        cand = RecipeCandidate.model_validate(r["candidates"][sel.candidate_id])
        h = build_handoff(r["run_id"], cand, sel, MealRequest.model_validate(r["request"]), snap, prof,
                          run_snapshot_ref=snap.ref(), run_snapshot_fp=(r.get("inputs") or {}).get("snapshot"),
                          run_profile_fp=(r.get("inputs") or {}).get("profile"))
        (rd / f"handoff_{sel.candidate_id}.json").write_text(h.model_dump_json(indent=1))
        handoff = json.loads(h.model_dump_json())
    robot = None
    if r.get("candidates"):
        rr, _ = recheck_candidates(r, MealRequest.model_validate(r["request"]), load_snapshot(ROOT / "fixtures/kitchens/chefbot_real.json"),
                                   load_profile("chefbot_real"), run_dir=rd / "recheck_robot", run_id=f"demo_{tag}_robot")
        robot = {x["candidate_id"]: x["label"] for x in rr.recommendations}
    out = {"turns": turns, "parser": info, "search_provider": live_search_provider(), "status": r["status"],
           "stop": r["stop_reason"], "metrics": r["metrics"], "semantic": r.get("semantic"),
           "parse_s": round(t_parse, 1), "wall_s": round(time.perf_counter() - t0, 1), "search_and_checks_s": round(t_search, 1),
           "model_spend_usd": round(model_budget.spent_usd() - spent0, 5),
           "queries": [q["text"] for rnd in r["rounds"] for q in rnd.get("queries", [])],
           "top": [{"title": x.title, "url": x.url, "label": x.label, "ir": x.candidate_id in extracted,
                    "matched": x.preference.get("matched"), "missed": x.preference.get("missed"),
                    "blockers": [b.explanation for b in x.blockers][:4], "robot_label": (robot or {}).get(x.candidate_id)}
                   for x in recs[:6]],
           "selected": sel.title if sel else None,
           "handoff": {k: handoff[k] for k in ("eligibility", "label", "dependency_source") if handoff and k in handoff} if handoff else None,
           "handoff_steps": len(handoff.get("steps") or []) if handoff else 0,
           "handoff_job": ("error" if handoff and isinstance(handoff.get("job"), dict) and handoff["job"].get("error") else
                           "compiled" if handoff and handoff.get("job") else None)}
    (rd / "demo_summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--followup", action="append", default=[])
    ap.add_argument("--tag", default="demo1")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    print(json.dumps(run([a.request] + a.followup, a.tag, k=a.k), indent=1)[:9000])
