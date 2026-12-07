"""Exploratory request suite (eval/exploratory/cases_v1.yaml): EXPLORATORY results, not a reviewed benchmark.

  python -m recipe_agent explore interpret [--tag run1]          request interpretation only (no search, no model)
  python -m recipe_agent explore live --ids V01,C04 [--tag run1]  full workflow with live web search (SerpApi)
  python -m recipe_agent explore report --tag run1                merge into REPORT.md

Each live case runs once (all turns applied), then its candidates are RECHECKED against the robot kitchen/profile
with no new search (logged as reuse). Summaries go to eval/exploratory/results/<tag>/; full runs (page captures)
under runs/explore/<tag>/ (git-ignored).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import yaml

from .parser_eval import normalize, score_case
from .request import parse_request, update_request

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval" / "exploratory" / "cases_v1.yaml"
OUT = ROOT / "eval" / "exploratory" / "results"
RUNS = ROOT / "runs" / "explore"
FIX = ROOT / "fixtures"
LIVE_BUDGET = dict(max_rounds=2, max_fetches=18, max_results=4, results_per_query=10, max_wall_s=150)
MEAT = re.compile(r"\b(chicken|beef|pork|bacon|ham|sausage|turkey|lamb|veal|prosciutto|pancetta|chorizo|salami|"
                  r"anchov\w*|fish|salmon|tuna|shrimp|prawn\w*|crab|lobster|gelatin|lard)\b", re.I)


def load_cases() -> list[dict]:
    return yaml.safe_load(CASES.read_text())["cases"]


def cases_sha() -> str:
    return hashlib.sha256(CASES.read_bytes()).hexdigest()[:16]


def use_cases(path: str | None) -> None:
    global CASES
    if path:
        CASES = (ROOT / path) if not Path(path).is_absolute() else Path(path)


def build_request(case: dict):
    req = parse_request(case["turns"][0])
    for t in case["turns"][1:]:
        req = update_request(req, t)
    return req


def _variety_ok(case: dict, req) -> list[str]:
    exp, got, errs = case.get("variety"), req.variety, []
    if not exp:
        if got and got.mode == "different" and got.avoid and not got.inferred:
            errs.append(f"invented variety wish: avoid {got.avoid}")
        return errs
    if not got:
        return [f"variety missed: expected {exp['mode']} {exp.get('avoid')}"]
    if got.mode != exp["mode"]:
        errs.append(f"variety mode {got.mode} != {exp['mode']}")
    miss = [a for a in exp.get("avoid") or [] if not any(a.rstrip("s") in g or g in a for g in got.avoid)]
    if miss:
        errs.append(f"variety avoid missed {miss} (got {got.avoid})")
    if exp.get("force") in ("soft", "hard") and got.force != exp["force"]:
        errs.append(f"variety force {got.force} != {exp['force']}")
    return errs


def interpret_one(case: dict, req=None) -> dict:
    t0 = time.perf_counter()
    req = req if req is not None else build_request(case)
    out = normalize(req)
    s = score_case({**case, "question": case["turns"][0]}, out)
    recent_got = [x for m in req.recent_meals for x in (m.cuisine, m.dish, m.protein, m.text.lower()) if x]
    s["recent_missed"] = [r for r in case.get("recent") or [] if not any(r.rstrip("s") in g for g in recent_got)]
    s["recent_invented"] = [m.text for m in req.recent_meals] if not case.get("recent") and req.recent_meals else []
    s["variety"] = _variety_ok(case, req)
    blocking = bool(out["blocking"])
    clar = case.get("clarify", "none")
    if clar == "none" and any(u["force"] == "hard" for u in case.get("unsupported") or []):
        clar = "ok"     # a hard unsupported requirement blocks by design (scorer fix 2026-12-05, after run1)
    s["clarify"] = ("missing required question" if clar == "required" and not blocking else
                    "asked a blocking question that was not needed" if clar == "none" and blocking else None)
    s["pantry_not_captured"] = list(case.get("pantry") or [])        # no MealRequest field for this yet
    soft_uns = [u for u in case.get("unsupported") or [] if u["force"] == "soft"]
    s["soft_unsupported_missed"] = [u["match"] for u in soft_uns if u["match"] in s["unsupported_missed"]]
    s["hard_unsupported_missed"] = [m for m in s["unsupported_missed"] if m not in s["soft_unsupported_missed"]]
    s["invented_hard"] = [x for x in s["invented"] if x.endswith("(hard)")]
    s["critical"] = bool(s["missed_hard"] or s["hard_as_soft"] or s["invented_hard"] or s["hard_unsupported_missed"]
                         or s["unsupported_proxy"] or s["clarify"] == "missing required question")
    s["ok_all"] = s["exact"] and not (s["recent_missed"] or s["recent_invented"] or s["variety"] or s["clarify"])
    s.update(id=case["id"], cat=case["cat"], turns=case["turns"], amb=case.get("amb"), ms=round((time.perf_counter() - t0) * 1000, 1),
             got={"constraints": [f"{c['kind']}:{c['value']} ({c['force']}{'' if c['scope'] in (['shared'], ['me']) else ' ' + '/'.join(c['scope'])})"
                                  for c in out["constraints"]],
                  "unsupported": [f"{u['text']} ({u['force']})" for u in out["unsupported"]], "servings": out["servings"],
                  "blocking": out["blocking"], "recent": [m.text for m in req.recent_meals],
                  "variety": req.variety.model_dump() if req.variety else None, "assumptions": out["assumptions"]})
    return s


def relax(s: dict, case: dict) -> dict:
    """Phrase-aware variant of the score, applied identically to every parser. The labels were written for closed
    word lists; a parser that keeps the person's own dish words ("pasta bake", "sweet and sour chicken") is not
    wrong for doing so. Relaxations (and nothing else):
      - an expected soft value counts as found when a produced value contains it as a word ("curry" in "thai curry");
      - a SOFT dish whose value appears verbatim in the request is the person's wording, not an invention;
      - such a soft dish is not a 'proxy' for an unchecked wish (it only steers search and ranking);
      - a soft unchecked wish counts as found when a produced soft dish phrase matches it."""
    import re as _re
    text = " ".join(case["turns"]).lower()
    vals = [g.split(":", 1)[1].rsplit(" (", 1)[0].lower() for g in s["got"]["constraints"]]
    soft_dishes = [g.split(":", 1)[1].rsplit(" (", 1)[0].lower() for g in s["got"]["constraints"]
                   if g.startswith("dish:") and "(soft" in g]
    word = lambda a, b: _re.search(r"\b" + _re.escape(a.rstrip("s")) + r"(?:e?s)?\b", b) is not None
    r = dict(s)
    r["missed_soft"] = [m for m in s["missed_soft"] if not any(word(m.split(":", 1)[1], v) for v in vals)]
    r["invented"] = [x for x in s["invented"] if not (x.startswith("dish:") and x.endswith("(soft)")
                                                      and x[5:-7].lower() in text)]
    r["unsupported_proxy"] = [x for x in s["unsupported_proxy"] if not (x.startswith("dish:") and x[5:].lower() in soft_dishes)]
    found = [m for m in s["unsupported_missed"] if any(_re.search(m, d) for d in soft_dishes)]
    r["unsupported_missed"] = [m for m in s["unsupported_missed"] if m not in found]
    r["soft_unsupported_missed"] = [m for m in s.get("soft_unsupported_missed", []) if m not in found]
    r["hard_unsupported_missed"] = [m for m in s.get("hard_unsupported_missed", []) if m not in found]
    r["invented_hard"] = [x for x in r["invented"] if x.endswith("(hard)")]
    r["exact"] = not any(r[k] for k in ("missed_hard", "missed_soft", "missed_either", "invented", "hard_as_soft",
                                         "soft_as_hard", "scope", "unsupported_missed", "unsupported_proxy",
                                         "unsupported_not_blocking")) and r["servings"] is None
    r["critical"] = bool(r["missed_hard"] or r["hard_as_soft"] or r["invented_hard"] or r["hard_unsupported_missed"]
                         or r["unsupported_proxy"] or r["clarify"] == "missing required question")
    return r


def replay_model(src_tag: str, out_tag: str, mode: str) -> Path:
    """Re-score RECORDED model responses (no calls). mode: raw | validated | floored (validated + rule floor)."""
    import hashlib
    from .request_llm import parse_json
    from .request_llm_explore import conversation_text, floor, to_request_explore, validate
    raw_dir = ROOT / "runs" / "explore_model" / src_tag
    rows = []
    for c in load_cases():
        k = hashlib.sha256(conversation_text(c["turns"]).encode()).hexdigest()[:12]
        f = sorted(raw_dir.glob(f"{k}_*.json"))
        if not f:
            continue
        rec = json.loads(f[0].read_text())
        req = to_request_explore(c["turns"], parse_json(rec["raw"]))
        fixes = []
        if mode in ("validated", "floored"):
            req, fixes = validate(req, c["turns"])
        if mode == "floored":
            req, more = floor(req, build_request(c), c["turns"])
            fixes += more
        row = interpret_one(c, req)
        row["corrections"] = fixes
        rows.append(row)
    d = OUT / out_tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "interpret.json").write_text(json.dumps({"cases_sha": cases_sha(), "parser": f"model replay ({mode}) of {src_tag}",
                                                 "rows": rows}, indent=1))
    return d / "interpret.json"


def interpret(tag: str) -> Path:
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    rows = [interpret_one(c) for c in load_cases()]
    (d / "interpret.json").write_text(json.dumps({"cases_sha": cases_sha(), "at": time.strftime("%Y-%m-%d %H:%M"),
                                                 "parser": "rules (request.parse_request + update_request)", "rows": rows}, indent=1))
    return d / "interpret.json"


def interpret_model(tag: str, approve_spend: float, ids: list[str] | None = None) -> Path:
    """Same cases, same scorer, exploratory model parser (request_llm_explore). Needs an approved USD cap; stops
    calling at the cap and scores what exists. A failed call is scored as a failed parse (empty request)."""
    from .request_llm_explore import CONFIG_EXPLORE, ExploreModelParser
    from .contracts import MealRequest
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    parser = ExploreModelParser(record_dir=ROOT / "runs" / "explore_model" / tag, cap_usd=approve_spend)
    rows = []
    for c in load_cases():
        if ids and c["id"] not in ids:
            continue
        try:
            req = parser.parse_turns(c["turns"])
            row = interpret_one(c, req)
        except RuntimeError as e:
            if "spend cap" in str(e):
                break
            row = interpret_one(c, MealRequest(id="failed", text=" ".join(c["turns"])))
            row["model_error"] = str(e)[:200]
        row["model_cost_usd"] = (parser.calls[-1].get("cost_usd") if parser.calls else None)
        row["model_latency_s"] = (parser.calls[-1].get("latency_s") if parser.calls else None)
        rows.append(row)
    (d / "interpret.json").write_text(json.dumps({"cases_sha": cases_sha(), "at": time.strftime("%Y-%m-%d %H:%M"),
                                                 "parser": f"model {CONFIG_EXPLORE}", "spent_usd": round(parser.spent, 5),
                                                 "cap_usd": approve_spend, "rows": rows}, indent=1))
    return d / "interpret.json"


# ------------------------------------------------------------------ live
def _quota():
    from .web import live_search_provider, serpapi_account
    if live_search_provider() != "serpapi":
        return None                     # Brave/DDG expose no free quota endpoint: --max-searches caps those runs
    q = serpapi_account()
    return q.get("total_searches_left") if isinstance(q, dict) else None


def live_one(case: dict, tag: str) -> dict:
    from .agent import Budget, recheck_candidates, run_agent
    from .capability import load_profile
    from .snapshot import load_snapshot
    from .web import LiveFetcher, Recorder, make_live_search
    req = build_request(case)
    snap = load_snapshot(FIX / "kitchens" / f"{case.get('kitchen', 'home_v1')}.json")
    prof = load_profile(case.get("profile", "home_cook"))
    rd = RUNS / tag / case["id"]
    rd.mkdir(parents=True, exist_ok=True)
    rec = Recorder(make_live_search(), LiveFetcher(), rd / "cache")
    t0 = time.perf_counter()
    res, _ = run_agent(req, snap, prof, rec, rec, strategy="loop", budget=Budget(**LIVE_BUDGET), run_dir=rd,
                       run_id=f"explore_{tag}_{case['id']}")
    wall = round(time.perf_counter() - t0, 1)
    r = json.loads((rd / "result.json").read_text()) if (rd / "result.json").exists() else res.__dict__
    row = summarize(case, r, wall)
    row["run_dir"] = str(rd.relative_to(ROOT))
    # same candidates, other kitchen + capability profile: no new search (reuse is logged in the recheck trace)
    if r.get("candidates"):
        rk = rd / "recheck_robot"
        rk.mkdir(exist_ok=True)
        t1 = time.perf_counter()
        rr, _ = recheck_candidates(r, req, load_snapshot(FIX / "kitchens" / "chefbot_real.json"), load_profile("chefbot_real"),
                                   run_dir=rk, run_id=f"explore_{tag}_{case['id']}_recheck")
        rj = json.loads((rk / "result.json").read_text())
        row["recheck_robot"] = {"reused_candidates": len(rj["candidates"]), "searches": 0, "s": round(time.perf_counter() - t1, 2),
                                "labels": _labels(rj)}
    return row


def _labels(r: dict) -> dict:
    out: dict[str, int] = {}
    for x in r.get("recommendations", []):
        out[x["label"]] = out.get(x["label"], 0) + 1
    return out


def summarize(case: dict, r: dict, wall: float) -> dict:
    recs, cands = r.get("recommendations", []), r.get("candidates", {})
    req = r["request"]
    hard_diets = [c["value"] for c in req["constraints"] if c["kind"] == "diet" and c["force"] == "hard"]
    suspicious = []
    for x in recs:
        if x["label"] != "eligible":
            continue
        c = cands.get(x["candidate_id"], {})
        if set(hard_diets) & {"vegetarian", "vegan"}:
            hits = [i["raw"] for i in c.get("ingredients", []) if MEAT.search(i["raw"]) and not re.search(r"\b(vegetable|veggie|plant|vegan|meatless|mushroom)\b", i["raw"], re.I)]
            if hits:
                suspicious.append({"url": x["url"], "lines": hits[:3]})
    soft_terms = [c["value"] for c in req["constraints"] if c["force"] == "soft" and c["kind"] in ("dish", "cuisine", "protein")]
    shown = [x for x in recs if x["label"] != "excluded"]
    top = shown[:3]
    rt = r.get("retrieval", {})
    n_extract_fail = sum(1 for c in cands.values() if not c.get("ingredients"))
    return {
        "id": case["id"], "cat": case["cat"], "turns": case["turns"], "status": r.get("status"), "stop": r.get("stop_reason"),
        "why": r.get("why"), "searches": r.get("metrics", {}).get("searches", 0), "fetches": r.get("metrics", {}).get("fetches", 0),
        "wall_s": wall, "queries": [q["text"] for rd in r.get("rounds", []) for q in rd["queries"]],
        "candidates": len(cands), "labels": _labels(r), "extraction_fail": n_extract_fail,
        "roundups": [{"url": x["url"], "followed": len(x.get("followed", []))} for x in rt.get("roundups", [])],
        "skipped": rt.get("skipped", []), "fetch_failures": len(rt.get("fetch_failures", [])),
        "search_errors": rt.get("search_errors", []),
        "top": [{"title": cands.get(x["candidate_id"], {}).get("title"), "url": x["url"], "label": x["label"],
                 "via": cands.get(x["candidate_id"], {}).get("found_via"),
                 "reason": next((b["explanation"] for b in x["blockers"]), "passes the modeled checks")} for x in top],
        "soft_terms": soft_terms,
        "soft_match_top": [any(t.lower() in (cands.get(x["candidate_id"], {}).get("title") or "").lower() for t in soft_terms) for x in top] if soft_terms else None,
        "suspicious_eligible": suspicious, "cost_usd": r.get("metrics", {}).get("llm", {}).get("cost_usd", 0) if r.get("metrics", {}).get("llm") else 0.0,
    }


def live(ids: list[str], tag: str, reserve: int = 0, max_searches: int | None = None) -> Path:
    from .web import live_search_provider
    if live_search_provider() != "serpapi" and not max_searches:
        raise SystemExit("set --max-searches: this provider has no quota endpoint to stop against")
    spent = 0
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    f = d / "live.jsonl"
    done = {json.loads(l)["id"] for l in f.read_text().splitlines()} if f.exists() else set()
    cases = {c["id"]: c for c in load_cases()}
    for cid in ids:
        if cid in done:
            continue
        q0 = _quota()
        if q0 is not None and q0 <= reserve:
            print(f"stopping: {q0} searches left, reserve {reserve}", flush=True)
            break
        if max_searches and spent + 4 > max_searches:      # a case uses up to 4 searches
            print(f"stopping: {spent} searches used, cap {max_searches}", flush=True)
            break
        try:
            row = live_one(cases[cid], tag)
        except Exception as e:      # a crash is a result
            row = {"id": cid, "cat": cases[cid]["cat"], "crash": f"{type(e).__name__}: {e}"[:300]}
        row["quota_before"], row["quota_after"] = q0, _quota()
        row["cases_sha"] = cases_sha()
        row["search_provider"] = live_search_provider()
        spent += row.get("searches") or 0
        with f.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(cid, row.get("status"), "searches", row.get("searches"), "quota", row["quota_after"], flush=True)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(prog="explore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("interpret"); a.add_argument("--tag", default="run1"); a.add_argument("--cases")
    a.add_argument("--parser", choices=["rules", "model"], default="rules")
    a.add_argument("--approve-spend", type=float, default=0.0, help="model parser only: hard USD cap (required)")
    a.add_argument("--ids", default="")
    b = sub.add_parser("live"); b.add_argument("--tag", default="run1"); b.add_argument("--ids", default="")
    b.add_argument("--cases")
    b.add_argument("--all-live", action="store_true")
    b.add_argument("--reserve", type=int, default=0, help="stop when the SerpApi allowance falls to this many searches")
    b.add_argument("--max-searches", type=int, default=None, help="cap on search calls for this run (required for Brave)")
    args = ap.parse_args(argv)
    use_cases(args.cases)
    if args.cmd == "interpret":
        if args.parser == "model":
            print(interpret_model(args.tag, args.approve_spend, [x for x in args.ids.split(",") if x] or None))
        else:
            print(interpret(args.tag))
    elif args.cmd == "live":
        if args.all_live:      # round-robin over categories, so an early stop still covers every category
            by: dict[str, list[str]] = {}
            for c in load_cases():
                if c.get("live"):
                    by.setdefault(c["cat"], []).append(c["id"])
            ids = [x for i in range(max(map(len, by.values()))) for v in by.values() if i < len(v) for x in [v[i]]]
        else:
            ids = [x for x in args.ids.split(",") if x]
        print(live(ids, args.tag, args.reserve, args.max_searches))


# ------------------------------------------------------------------ analysis (by stage)
def analyze(tag: str, interp_tag: str | None = None) -> dict:
    """Stage-by-stage first-failure classification for live rows + an automatic usefulness proxy.
    The proxy is a heuristic; the report pairs it with a manually reviewed sample."""
    d = OUT / tag
    rows = [json.loads(l) for l in (d / "live.jsonl").read_text().splitlines()]
    interp = {r["id"]: r for r in json.loads((OUT / (interp_tag or tag) / "interpret.json").read_text())["rows"]} \
        if (OUT / (interp_tag or tag) / "interpret.json").exists() else {}
    out = []
    for row in rows:
        if row.get("crash"):
            out.append({"id": row["id"], "cat": row["cat"], "crash": row["crash"], "stages": ["extraction (crash)"],
                        **{k: 0 for k in ("searches", "fetches", "wall_s", "candidates", "readable", "eligible", "close",
                                          "on_topic_close", "useful_auto", "unit_unknown_blockers", "diet_unknown_blockers",
                                          "alt_fail", "roundups", "skipped_video", "fetch_failures", "cost_usd")},
                        "queries": [], "recheck_robot": None, "top": []})
            continue
        rd = ROOT / row["run_dir"]
        r = json.loads((rd / "result.json").read_text())
        cands, recs = r["candidates"], r["recommendations"]
        readable = [x for x in recs if cands[x["candidate_id"]].get("ingredients") and cands[x["candidate_id"]]["source_kind"] == "json-ld"]
        nmiss = lambda x: sum(b["dimension"] == "inventory" and b["verdict"] == "fail" for b in x["blockers"])
        close = [x for x in readable if x["label"] == "eligible" or (x["label"] == "missing_ingredients" and nmiss(x) <= 2)]
        softw = [w.lower() for w in row.get("soft_terms") or []]
        on_topic = lambda x: not softw or any(w in (cands[x["candidate_id"]]["title"] or "").lower() for w in softw)
        unit_unk = sum("no conversion between these units" in b["explanation"] for x in recs for b in x["blockers"])
        diet_unk = sum("not in the reviewed food list" in b["explanation"] for x in recs for b in x["blockers"])
        alt_fail = sum(b["verdict"] == "fail" and " or " in (b.get("subject") or "") for x in recs for b in x["blockers"]
                       if b["dimension"] == "dietary")
        it = interp.get(row["id"], {})
        stages = []
        if it and (it.get("critical") or not it.get("ok_all")):
            stages.append("request understanding" if not row["id"].startswith("F") else "follow-up state")
        if row["candidates"] == 0 or row.get("search_errors"):
            stages.append("retrieval")
        elif len(readable) < 3:
            stages.append("retrieval")            # too few readable recipe pages came back
        if row["candidates"] and (len(recs) - len(readable)) / max(1, len(recs)) > 0.4:
            stages.append("extraction")
        if row.get("suspicious_eligible"):
            stages.append("constraint checking")
        if softw and readable and any(on_topic(x) for x in readable) and not on_topic(readable[0]):
            stages.append("ranking")
        if not close:
            stages.append("presentation (nothing close to usable)")
        useful = bool([x for x in close if on_topic(x)])
        out.append({"id": row["id"], "cat": row["cat"], "turns": row["turns"], "status": row["status"],
                    "searches": row["searches"], "fetches": row["fetches"], "wall_s": row["wall_s"],
                    "candidates": row["candidates"], "readable": len(readable), "eligible": row["labels"].get("eligible", 0),
                    "close": len(close), "on_topic_close": sum(on_topic(x) for x in close), "useful_auto": useful,
                    "unit_unknown_blockers": unit_unk, "diet_unknown_blockers": diet_unk, "alt_fail": alt_fail,
                    "roundups": len(row["roundups"]), "skipped_video": len(row["skipped"]), "fetch_failures": row["fetch_failures"],
                    "stages": stages or ["none"], "queries": row["queries"], "recheck_robot": row.get("recheck_robot"),
                    "top": row["top"], "cost_usd": row.get("cost_usd", 0.0)})
    (d / "analysis.json").write_text(json.dumps(out, indent=1))
    return {"n": len(out), "path": str(d / "analysis.json")}
