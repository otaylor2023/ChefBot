"""CLI. Run from recipe_planning/:

  python -m recipe_agent run --request "Gluten-free dinner for two" --snapshot fixtures/kitchens/home_v1.json
        [--profile NAME] [--mode fixture|live|replay] [--replay RUN_DIR] [--strategy loop|one_pass]
        [--llm MODEL | --gold-replay] [--rounds 3 --fetches 12 --results 3] [--followup "make that four servings"]
  python -m recipe_agent select RUN_DIR CANDIDATE_ID [--snapshot newer.json]
  python -m recipe_agent serve [--port 8765]
  python -m recipe_agent eval [--scenarios eval/scenarios.yaml] [--out eval/results]
  python -m recipe_agent report RUN_DIR [--html out.html]
  python -m recipe_agent cases          replay manual regression cases (eval/manual_cases) offline
  python -m recipe_agent export-profile path/to/agent.yaml --name NAME

No robot code is imported or run. Live mode reaches the web (search + recipe pages) only.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from recipe_agent.agent import Budget, run_agent  # noqa: E402
from recipe_agent.capability import load_profile, profile_from_agent_config, profile_to_yaml  # noqa: E402
from recipe_agent.contracts import MealRequest, RecipeCandidate, Recommendation  # noqa: E402
from recipe_agent.handoff import build_handoff  # noqa: E402
from recipe_agent.request import parse_request, update_request  # noqa: E402
from recipe_agent.snapshot import load_snapshot  # noqa: E402
from recipe_agent.web import make_providers  # noqa: E402

FIXTURES = ROOT / "fixtures" / "web"
RUNS = ROOT / "runs"


def make_interpreter(args):
    if getattr(args, "gold_replay", False):
        from recipe_agent.llm import gold_replay_interpreter
        return gold_replay_interpreter(ROOT)
    if getattr(args, "llm", None):
        from recipe_agent.llm import Interpreter
        return Interpreter(args.llm)
    return None


def do_run(args) -> Path:
    req = parse_request(args.request)
    for f in args.followup or []:
        req = update_request(req, f)
    snap = load_snapshot(args.snapshot)
    prof = load_profile(args.profile or snap.capability_profile)
    budget = Budget(max_rounds=args.rounds, max_fetches=args.fetches, max_results=args.results)
    from recipe_agent.agent import run_agent as _r  # noqa
    import time
    run_dir = Path(args.out) if args.out else RUNS / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    search, fetcher = make_providers(args.mode, FIXTURES, cache_dir=run_dir / "cache",
                                     replay_dir=Path(args.replay) / "cache" if args.replay else None,
                                     urls=Path(args.urls).read_text().splitlines() if args.urls else None)
    interp = make_interpreter(args)
    if interp is not None and hasattr(interp, "record_dir"):
        interp.record_dir = run_dir / "cache" / "llm"          # model responses, for exact replay
    elif interp is None and args.mode == "replay" and (Path(args.replay) / "cache" / "llm").is_dir():
        from recipe_agent.llm import RecordedInterpreter
        interp = RecordedInterpreter(Path(args.replay) / "cache" / "llm")   # replay the recorded extractions too
    res, tr = run_agent(req, snap, prof, search, fetcher, strategy=args.strategy, budget=budget,
                        interpreter=interp, run_dir=run_dir, run_id=run_dir.name)
    (run_dir / "request.json").write_text(req.model_dump_json(indent=1))
    (run_dir / "snapshot.json").write_text(snap.model_dump_json(indent=1))
    print_summary(res.to_json())
    print(f"\nrun dir: {run_dir}\ntrace:   {run_dir / 'trace.jsonl'} ({len(tr.events)} events)")
    return run_dir


def print_summary(res: dict) -> None:
    req = res["request"]
    print(f"REQUEST  {req['text']!r}" + (f"  (+ {req['history']})" if req.get("history") else ""))
    for c in req["constraints"]:
        print(f"  {c['id']:4s} {c['force']:4s} {c['kind']:18s} {c['value']:14s} scope={','.join(c['scope'])}  <- {c['source_text'][:60]!r}")
    for a in req["assumptions"]:
        print(f"  assumption: {a}")
    print(f"KITCHEN  {res['snapshot']['id']}@v{res['snapshot']['version']}   PROFILE {res['profile']['name']} "
          f"({res['profile']['environment']})   STRATEGY {res['strategy']}")
    print(f"STATUS   {res['status']}  (stop: {res['stop_reason']})   {res['metrics']}")
    recs = {r["candidate_id"]: r for r in res["recommendations"]}
    for title, ids in (("ELIGIBLE (passes modeled constraints)", res["shortlist"]), ("CONDITIONAL", res["conditional"]),
                       ("EXCLUDED", res["excluded"])):
        print(f"\n{title}")
        if not ids:
            print("  (none)")
        for cid in ids:
            r = recs[cid]
            print(f"  [{r['label']}] {r['title']}  <{r['url']}>  id={cid}" + (f"  variant: {r['variant_changes']}" if r["variant_changes"] else ""))
            if r["preference"]["matched"] or r["preference"]["missed"]:
                print(f"      preferences matched {r['preference']['matched']} missed {r['preference']['missed']}")
            for b in r["blockers"][:5]:
                print(f"      - {b['dimension']}/{b['verdict']}: {b['explanation'][:100]}  -> {b['change_needed'][:80]}")
    if res["next_steps"]:
        print("\nNEXT STEPS")
        for s in res["next_steps"]:
            print(f"  {s}")


def do_select(args) -> Path:
    run_dir = Path(args.run_dir)
    res = json.loads((run_dir / "result.json").read_text())
    req = MealRequest.model_validate(res["request"])
    cand = RecipeCandidate.model_validate(res["candidates"][args.candidate_id])
    orig = next((Recommendation.model_validate(r) for r in res["recommendations"] if r["candidate_id"] == args.candidate_id), None)
    latest = load_snapshot(args.snapshot) if args.snapshot else load_snapshot(run_dir / "snapshot.json")
    prof = load_profile(args.profile or res["profile"]["name"])
    run_ref = f"{res['snapshot']['id']}@v{res['snapshot']['version']}"
    from recipe_agent.trace import Tracer
    h = build_handoff(res["run_id"], cand, orig, req, latest, prof, run_snapshot_ref=run_ref)
    out = run_dir / f"handoff_{args.candidate_id}.json"
    out.write_text(h.model_dump_json(indent=1))
    tr_path = run_dir / "trace.jsonl"
    n = sum(1 for _ in tr_path.open()) if tr_path.exists() else 0
    tr = Tracer(res["run_id"])
    tr._n = n
    tr.path = tr_path
    e = tr.event("select", f"selected {cand.title}; recheck against {latest.ref()}: {h.label} -> handoff {h.eligibility}"
                 + (" (snapshot changed)" if h.validation["stale_snapshot"] else ""), candidate_id=cand.id,
                 constraint_ids=[c.id for c in req.hard()],
                 output={"eligibility": h.eligibility, "label": h.label, "validation": h.validation})
    tr.event("export", f"planning handoff written: {out.name} ({len(h.steps)} steps, deps from {h.dependency_source})",
             parent=e, candidate_id=cand.id, output={"path": str(out)})
    print(f"HANDOFF  {h.recipe['title']}  -> {h.eligibility.upper()} ({h.label})  snapshot {h.snapshot}")
    print(f"  validation: {h.validation}")
    for b in h.remaining_blockers:
        print(f"  blocker {b.dimension}/{b.verdict}: {b.explanation[:100]}")
    for s in h.steps:
        print(f"  {s.id:12s} after {','.join(s.depends_on) or '-':10s} [{s.capability}] {s.text[:90]}")
    print(f"written: {out}")
    return out


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["campaign"]:                 # evaluation campaign has its own CLI (recipe_agent/campaign.py)
        from recipe_agent.envfile import load_env
        load_env()  # campaign runs call the model too; without this every agent step failed "API key is not set"
        from recipe_agent.campaign import main as cmain
        return cmain(args[1:])
    ap = argparse.ArgumentParser(prog="recipe_agent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--request", required=True)
    r.add_argument("--followup", action="append")
    r.add_argument("--snapshot", required=True)
    r.add_argument("--profile")
    r.add_argument("--mode", default="fixture", choices=["fixture", "live", "replay"])
    r.add_argument("--replay", help="run dir whose cache/ to replay")
    r.add_argument("--urls", help="live mode without a search API: a file of candidate recipe URLs")
    r.add_argument("--strategy", default="loop", choices=["loop", "one_pass"])
    r.add_argument("--llm", help="extract with this model through recipe_ir (e.g. gpt-5-mini, openrouter:anthropic/claude-haiku-5.5)")
    r.add_argument("--gold-replay", action="store_true", help="use recorded human extractions where available")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--fetches", type=int, default=12)
    r.add_argument("--results", type=int, default=3)
    r.add_argument("--out")
    s = sub.add_parser("select")
    s.add_argument("run_dir")
    s.add_argument("candidate_id")
    s.add_argument("--snapshot")
    s.add_argument("--profile")
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--host", default="127.0.0.1")
    e = sub.add_parser("eval")
    e.add_argument("--scenarios", default=str(ROOT / "eval" / "scenarios.yaml"))
    e.add_argument("--out", default=str(ROOT / "eval" / "results"))
    e.add_argument("--repeats", type=int, default=1)
    p = sub.add_parser("report")
    p.add_argument("run_dir")
    p.add_argument("--html")
    rs = sub.add_parser("real-source", help="real-page evaluation: fetch | show | eval")
    rs.add_argument("what", choices=["fetch", "show", "eval"])
    sub.add_parser("cases", help="replay the manually saved regression cases (eval/manual_cases) offline")
    pe = sub.add_parser("parser-eval", help="rule vs model request parser: status | freeze | run | score")
    pe.add_argument("what", choices=["status", "freeze", "run", "score"])
    pe.add_argument("--approve-spend", type=float)
    pe.add_argument("--results")
    cg = sub.add_parser("catalog", help="local recipe catalog from recipe-site sitemaps: build | stats")
    cg.add_argument("what", choices=["build", "stats"])
    cg.add_argument("--per-site", type=int, default=150)
    cg.add_argument("--seed", type=int, default=1)
    ex = sub.add_parser("explore", help="exploratory request suite: interpret | live (see recipe_agent/explore.py)")
    ex.add_argument("rest", nargs=argparse.REMAINDER)
    x = sub.add_parser("export-profile")
    x.add_argument("agent_yaml")
    x.add_argument("--name")
    a = ap.parse_args(argv)
    from recipe_agent.envfile import load_env
    load_env()  # API keys from the nearest .env; values are never printed
    if a.cmd == "run":
        do_run(a)
    elif a.cmd == "select":
        do_select(a)
    elif a.cmd == "serve":
        from recipe_agent.server import serve
        serve(a.host, a.port)
    elif a.cmd == "eval":
        from recipe_agent.evaluate import main as ev
        ev(Path(a.scenarios), Path(a.out), a.repeats)
    elif a.cmd == "report":
        from recipe_agent.report import write_report
        print(write_report(Path(a.run_dir), Path(a.html) if a.html else None))
    elif a.cmd == "real-source":
        from recipe_agent.realsource import main as rsmain
        rsmain(a.what)
    elif a.cmd == "cases":
        from recipe_agent.cases import run_cases
        sys.exit(1 if run_cases() else 0)
    elif a.cmd == "parser-eval":
        from recipe_agent.parser_eval import main as pmain
        pmain(a.what, a.approve_spend, a.results)
    elif a.cmd == "catalog":
        from recipe_agent.catalog import main as cmain
        cmain(a.what, a.per_site, a.seed)
    elif a.cmd == "explore":
        from recipe_agent.explore import main as xmain
        xmain(a.rest)
    elif a.cmd == "export-profile":
        print(profile_to_yaml(profile_from_agent_config(a.agent_yaml, a.name)))


if __name__ == "__main__":
    main()
