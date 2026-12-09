"""Structured evaluation campaign (eval/campaign/README.md).

    python -m recipe_agent campaign status                 cases, review state, manifest drift, budget
    python -m recipe_agent campaign validate               schema + every named check exists
    python -m recipe_agent campaign estimate --set fresh --arms agent,baseline --repeats 1
    python -m recipe_agent campaign run --set fresh --arm agent --web catalog --approve-spend 0.40
    python -m recipe_agent campaign score RUN_DIR          re-score recorded runs offline (no model calls)

Order enforced by code (same pattern as parser_eval):
  1. Jack reviews the case expectations on /evals. Reviews are appended to eval/campaign/reviews/jack.jsonl by that
     page only, bound to the case hash; editing a case makes its review stale. Code never writes a review for him.
  2. `run --set fresh` refuses unless every case in the set carries a current 'agree' review by jack, and freezes the
     manifest (code revision, model, prompt hash, rule versions, corpus snapshot, profiles, limits) into the run dir.
  3. Spend: `--approve-spend` must cover the worst-case estimate and stay under the session ledger cap. The model
     budget ledger (model_budget) still refuses any call over the cap. Nothing buys credits.
  4. First-run results are kept as written. Re-runs after fixes go to a new run dir labelled `after_fix`.

Automatic checks are machine-checkable invariants over what the product recorded (result.json, the Details payload,
the trace). They never replace the human usefulness rubric (0/1/2), which is stored separately in
eval/campaign/reviews/jack_usefulness.jsonl, also written only from /evals.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "eval" / "campaign"
SETS = {"fresh": D / "cases" / "review_12.yaml", "regressions": D / "cases" / "regressions.yaml"}
REVIEWS = D / "reviews" / "jack.jsonl"
USEFULNESS = D / "reviews" / "jack_usefulness.jsonl"
RUNS = D / "runs"                      # git-ignored: recorded runs, raw web captures
STEP_KINDS = {"say", "context", "setup_edit", "select", "reload"}
CATEGORIES = {"ordinary", "diet", "conversation", "setup", "retrieval", "tags", "regression"}
# Experiments are reported separately, never pooled:
#   catalog_comparison   agent vs one-pass baseline, single request, retrieval served by the LOCAL CATALOG for both
#                        arms ('web' search = catalog search; not live-web performance)
#   agent_only           multi-turn, switch, setup and selection cases the baseline cannot express
#   injected_recovery    harness-injected fetch failures; measures recovery under faults, not ordinary retrieval
EXPERIMENTS = {"catalog_comparison", "agent_only", "injected_recovery"}
MEASURES = ["request understanding", "constraint correctness", "recommendation usefulness (automatic proxies)",
            "conversation consistency", "agent decisions", "evidence consistency", "selection outcome"]


# ------------------------------------------------------------------ cases and reviews
def case_sha(case: dict) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def load_set(name: str) -> dict:
    return yaml.safe_load(SETS[name].read_text())


def all_cases() -> list[dict]:
    out = []
    for name in SETS:
        if SETS[name].exists():
            out += [dict(c, _set=name) for c in load_set(name)["cases"]]
    return out


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def reviews() -> dict:
    """Latest review per case (the file is append-only; history stays visible)."""
    out = {}
    for r in _jsonl(REVIEWS):
        out[r["case_id"]] = r
    return out


def review_state(case: dict, rv: dict | None = None) -> dict:
    r = (rv if rv is not None else reviews()).get(case["id"])
    if not r:
        return {"state": "not reviewed"}
    clean = {k: v for k, v in case.items() if not k.startswith("_")}
    return {**r, "state": "stale (case changed after review)" if r.get("case_sha") != case_sha(clean) else r["verdict"]}


def record_review(case_id: str, verdict: str, note: str, reviewer: str) -> dict:
    """Called only by the /evals page when Jack clicks. verdict: agree | disagree | needs_change."""
    if verdict not in ("agree", "disagree", "needs_change") or reviewer != "jack":
        raise ValueError("verdict must be agree|disagree|needs_change, reviewer jack")
    case = next(c for c in all_cases() if c["id"] == case_id)
    clean = {k: v for k, v in case.items() if not k.startswith("_")}
    row = {"case_id": case_id, "reviewed_by": reviewer, "verdict": verdict, "note": (note or "").strip()[:2000],
           "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "case_sha": case_sha(clean), "case_set": case["_set"]}
    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def record_usefulness(run: str, case_id: str, arm: str, rep: int, score: int, note: str, reviewer: str) -> dict:
    """Human rubric for recommendation usefulness: 0 unusable, 1 partly useful, 2 useful. /evals page only."""
    if score not in (0, 1, 2) or reviewer != "jack":
        raise ValueError("score 0|1|2, reviewer jack")
    row = {"run": run, "case_id": case_id, "arm": arm, "rep": rep, "score": score, "note": (note or "")[:2000],
           "reviewed_by": reviewer, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with USEFULNESS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# ------------------------------------------------------------------ manifest (what is being evaluated)
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "missing"


def manifest() -> dict:
    from . import orchestrator as O
    from .catalog import ENTRIES
    rules = {}
    for p in sorted((ROOT / "recipe_agent" / "rules").glob("*.yaml")):
        y = yaml.safe_load(p.read_text()) or {}
        rules[p.stem] = {"version": y.get("version"), "sha": _sha(p)}
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "recipe_agent"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        head, dirty = "unknown", True
    n_entries = sum(1 for _ in ENTRIES.open()) if ENTRIES.exists() else 0
    return {"git_head": head, "uncommitted_changes_in_recipe_agent": dirty, "code_rev": O.CODE_REV,
            "agent_model": O.AGENT_MODEL, "ir_model": O.IR_MODEL,
            "system_prompt_sha": hashlib.sha256(O.SYSTEM.encode()).hexdigest()[:12],
            "tools_sha": hashlib.sha256(json.dumps(getattr(O, "TOOLS", None), sort_keys=True, default=str).encode()).hexdigest()[:12],
            "rules": rules, "corpus": {"entries_sha": _sha(ENTRIES), "entries": n_entries},
            "profiles": {p.stem: _sha(p) for p in sorted((ROOT / "fixtures" / "kitchens").glob("*.json"))},
            "limits": dict(O.LIMITS), "case_sets": {k: _sha(v) for k, v in SETS.items()},
            "scoring_code": _sha(Path(__file__))}


# ------------------------------------------------------------------ validation
def validate() -> list[str]:
    errs = []
    seen = set()
    for c in all_cases():
        cid = c.get("id", "?")
        if cid in seen:
            errs.append(f"{cid}: duplicate id")
        seen.add(cid)
        if c.get("category") not in CATEGORIES:
            errs.append(f"{cid}: unknown category {c.get('category')}")
        steps = c.get("steps") or []
        for i, st in enumerate(steps, 1):
            if len(st) != 1 or next(iter(st)) not in STEP_KINDS:
                errs.append(f"{cid} step {i}: one of {sorted(STEP_KINDS)}")
        for ch in (c.get("expect") or {}).get("checks", []):
            if ch.get("check") not in CHECKS:
                errs.append(f"{cid}: unknown check {ch.get('check')}")
            s = ch.get("step")
            if s is not None and not (1 <= s <= len(steps)):
                errs.append(f"{cid}: check {ch['check']} names step {s} of {len(steps)}")
        if c.get("experiment") is not None and c["experiment"] not in EXPERIMENTS:
            errs.append(f"{cid}: experiment must be one of {sorted(EXPERIMENTS)}")
        if c.get("experiment") == "catalog_comparison" and [next(iter(s_)) for s_ in steps] != ["say"]:
            errs.append(f"{cid}: catalog_comparison cases are a single request")
        if (c.get("start") or {}).get("inject") and c.get("experiment") not in (None, "injected_recovery"):
            errs.append(f"{cid}: a case with injected faults belongs to the injected_recovery experiment")
        o = c.get("oracle")
        if o:
            lab = oracle_labels().get(o.get("labels", cid))
            if lab is None:
                errs.append(f"{cid}: oracle labels '{o.get('labels', cid)}' not found in {ORACLE_LABELS.name}")
            for st_, sp in (o.get("steps") or {}).items():
                if not (1 <= int(st_) <= len(steps)):
                    errs.append(f"{cid}: oracle step {st_} of {len(steps)}")
                if set(sp.get("map") or {}) - set(sp.get("requires") or []):
                    errs.append(f"{cid}: oracle map names a requirement not in requires")
        if c["_set"] == "fresh":
            for k in ("acceptable", "fail_if"):
                if not (c.get("expect") or {}).get(k):
                    errs.append(f"{cid}: expect.{k} is required for fresh cases")
            if "ambiguous" not in c:
                errs.append(f"{cid}: say 'ambiguous: none recorded' explicitly")
    return errs


# ------------------------------------------------------------------ estimate
def _history_rates() -> dict:
    """Per-call costs from the ledger, per-turn usage from recorded sessions (so the estimate is not invented)."""
    from . import model_budget as MB
    rows = _jsonl(MB.LEDGER)
    by = {}
    for r in rows:
        by.setdefault(r.get("kind"), []).append(r.get("cost_usd") or 0.0)
    calls, webs, fetches, walls = [], [], [], []
    for p in (ROOT / "runs" / "agent").glob("*/turn_*/result.json"):
        try:
            d = json.loads(p.read_text())
        except ValueError:
            continue
        n = d.get("counts") or {}
        calls.append(n.get("steps", 0))
        webs.append(n.get("web_searches", 0))
        fetches.append(n.get("fetches", 0))
        if d.get("wall_s"):
            walls.append(d["wall_s"])
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0
    q90 = lambda xs: sorted(xs)[int(0.9 * (len(xs) - 1))] if xs else 0.0
    return {"agent_call_usd": mean(by.get("agent", [])) or 0.0015, "parse_usd": mean(by.get("parse", [])) or 0.0005,
            "ir_usd": max(by.get("recipe_ir", [0.02]) or [0.02]), "calls_per_turn_mean": mean(calls) or 5,
            "web_per_turn_mean": mean(webs), "fetch_per_turn_mean": mean(fetches),
            "wall_s_median": statistics.median(walls) if walls else None, "wall_s_p90": q90(walls),
            "sample_turns": len(calls)}


def estimate(set_name: str, arms: list[str], repeats: int = 1, cases: list[dict] | None = None) -> dict:
    """Spend estimate for the cases a run will actually execute (default: the whole set)."""
    from .orchestrator import LIMITS
    r = _history_rates()
    cases = cases if cases is not None else load_set(set_name)["cases"]
    turns = sum(sum(1 for s in c["steps"] if next(iter(s)) in ("say", "context", "setup_edit")) for c in cases)
    selects = sum(sum(1 for s in c["steps"] if next(iter(s)) == "select") for c in cases)
    single = [c for c in cases if baseline_compatible(c)]
    out = {"set": set_name, "cases": len(cases), "turns": turns, "selects": selects, "repeats": repeats, "rates": r, "arms": {}}
    for arm in arms:
        if arm == "agent":
            typ = turns * (r["calls_per_turn_mean"] * r["agent_call_usd"] + r["parse_usd"]) + selects * r["ir_usd"]
            worst = turns * (LIMITS["steps"] * r["agent_call_usd"] + r["parse_usd"]) + selects * r["ir_usd"]
            web = turns * LIMITS["web_searches"]
        else:                                   # one-pass baseline: rule parser, no agent model, shortlist IR off
            typ = worst = 0.0
            web = 0
        out["arms"][arm] = {"cases": len(cases) if arm == "agent" else len(single), "typical_usd": round(typ * repeats, 3),
                            "worst_usd": round(worst * repeats, 3), "max_web_searches": web * repeats}
    from . import model_budget as MB
    out["ledger"] = MB.status()
    return out


def baseline_compatible(case: dict) -> bool:
    """The one-pass baseline answers a single request; multi-turn, switch and setup steps are agent-only."""
    kinds = [next(iter(s)) for s in case["steps"]]
    if case.get("experiment"):
        return kinds == ["say"] and case["experiment"] in ("catalog_comparison", "injected_recovery")
    return kinds == ["say"]


# ------------------------------------------------------------------ run
class FailFirst:
    """Fault injection for retrieval/recovery cases: the first n fetches return an error (recorded as injected)."""

    def __init__(self, fetcher, n: int):
        self.f, self.n, self.failed, self.ok = fetcher, n, [], []
        self.name = f"fail_first_{n}({getattr(fetcher, 'name', '?')})"

    def fetch(self, url: str):
        from .web import FetchResult
        if len(self.failed) < self.n:
            self.failed.append(url)
            return FetchResult(url, None, error="injected failure (evaluation harness)")
        r = self.f.fetch(url)
        if not getattr(r, "error", None):
            self.ok.append(url)
        return r


def _providers(web: str, run_dir: Path, case: dict):
    """web: catalog (controlled: the same local catalog serves 'web' search for both arms, no network) |
    live (records every response under run_dir/web/<case> for later replay) | replay:<run_dir> (warm, offline)."""
    from .catalog import CatalogFetcher, CatalogSearch
    from .web import LiveFetcher, Recorder, ReplayFetcher, ReplaySearch, make_live_search
    if web == "catalog":
        s, f = CatalogSearch(), CatalogFetcher()
    elif web == "live":
        rec = Recorder(make_live_search(), LiveFetcher(), run_dir / "web" / case["id"])
        s, f = rec, rec
    elif web.startswith("replay:"):
        src = Path(web.split(":", 1)[1]) / "web" / case["id"]
        s, f = ReplaySearch(src), ReplayFetcher(src)
    else:
        raise SystemExit("--web catalog | live | replay:<run dir>")
    inj = (case.get("start") or {}).get("inject") or {}
    if inj.get("fail_first_fetches"):
        f = FailFirst(f, int(inj["fail_first_fetches"]))
    return s, f


def _result_sha(sess, turn: int) -> str | None:
    p = sess.dir / f"turn_{turn}" / "result.json"
    return _sha(p) if p.exists() else None


def _parse_cost(e: dict) -> float:
    """A parse event carries no cost_usd: the parser's own model calls are listed in output.parser.calls. A cached
    parse repeats the earlier output, so it is counted only when the parse actually ran (meta.kind != 'cache')."""
    if e.get("stage") != "parse" or (e.get("meta") or {}).get("kind") == "cache" or "(cached" in (e.get("summary") or ""):
        return 0.0
    calls = (((e.get("output") or {}).get("parser") or {}).get("calls")) or []
    return sum((c.get("cost_usd") or 0) for c in calls if isinstance(c, dict))


def _trace_costs(path: Path) -> dict:
    ev = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    return {"cost_usd": round(sum((e.get("cost_usd") or 0) + _parse_cost(e) for e in ev), 6),
            "parse_cost_usd": round(sum(_parse_cost(e) for e in ev), 6),
            "model_calls": sum(1 for e in ev if (e.get("meta") or {}).get("kind") == "llm"),
            "queries": [((e.get("input") or {}).get("query") or e.get("summary", "")) for e in ev if e.get("stage") == "web_search"],
            "events": len(ev)}


def _details_for(sess, res: dict) -> dict:
    """The Details payload for every card of this step, built the same way the sheet builds it (no model calls)."""
    from . import server as S
    S.SESSIONS[sess.s["id"]] = sess
    out = {}
    for c in (res or {}).get("cards", []):
        try:
            out[c["id"]] = S.agent_recipe(sess.s["id"], c["id"], turn=res.get("turn"))
        except Exception as e:                  # recorded, scored as an evidence failure, never hidden
            out[c["id"]] = {"error": f"{type(e).__name__}: {e}"}
    return out


def run_case(case: dict, arm: str, rep: int, run_dir: Path, web: str) -> dict:
    from .orchestrator import STATE_ROOT, Session
    search, fetcher = _providers(web, run_dir, case)
    st = case.get("start") or {}
    rec = {"case_id": case["id"], "arm": arm, "rep": rep, "web": web, "steps": [], "error": None}
    t_case = time.perf_counter()
    if arm == "baseline":
        return _run_baseline(case, rec, search, fetcher, run_dir)
    from .orchestrator import Corpus
    from .catalog import load_entries
    # start.corpus: catalog (default) | none. 'none' leaves the saved collection empty so every recipe has to come
    # through search_web -> fetch (used to make injected fetch failures bite; the 'web' is still the catalog).
    catalog = [] if st.get("corpus") == "none" else load_entries()
    sess = Session.new(kitchen=st.get("setup", "home_v1"), profile=st.get("profile", "home_cook"),
                       search=search, fetcher=fetcher,
                       corpus_=Corpus(directory=run_dir / "corpus" / f"{case['id']}_{rep}", catalog=catalog))
    sess.s["id"] = f"eval_{run_dir.name}_{case['id']}_{arm}_{rep}".replace("-", "_")
    sess.dir = STATE_ROOT / sess.s["id"]
    sess.set_context(st.get("context") or {})
    rec["session_id"] = sess.s["id"]
    shas = {}
    for i, step in enumerate(case["steps"], 1):
        kind, arg = next(iter(step.items()))
        row = {"step": i, "kind": kind, "input": arg}
        t0 = time.perf_counter()
        try:
            if kind == "say":
                res = sess.turn(arg)
            elif kind == "context":
                ch = sess.set_context(arg)
                res = sess.turn(None, action={"type": "context", "changes": ch})
            elif kind == "setup_edit":
                kit = json.loads(json.dumps(sess.setup_at(sess.setup_rev())["kitchen"]))
                if arg.get("remove_ingredient"):
                    kit["ingredients"] = [x for x in kit["ingredients"] if x["name"] != arg["remove_ingredient"]]
                entry = sess.save_setup(kit, sess.setup_at(sess.setup_rev()).get("profile") or "home_cook",
                                        note=arg.get("note", "edited"))
                res = sess.turn(None, action={"type": "setup", "rev": entry["rev"], "diff": entry["diff"]})
            elif kind == "select":
                prev = next(r for r in reversed(rec["steps"]) if (r.get("result") or {}).get("cards"))
                cid = prev["result"]["cards"][arg.get("card", 1) - 1]["id"]
                res = {"selection": sess.select(cid), "candidate_id": cid}
            elif kind == "reload":
                again = Session.load(sess.s["id"])
                cur = again.setup_at(again.setup_rev())
                res = {"reload": {"setup_current": again.setup_rev(),
                                  "ingredients": [x["name"] for x in cur["kitchen"].get("ingredients", [])]}}
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            res = None
        row["wall_s"] = round(time.perf_counter() - t0, 2)
        row["result"] = res
        if res and res.get("turn"):
            row["details"] = _details_for(sess, res)
            row["trace"] = _trace_costs(sess.dir / f"turn_{res['turn']}" / "trace.jsonl")
            shas[res["turn"]] = _result_sha(sess, res["turn"])
        elif kind == "select" and res:
            sel = sorted(sess.dir.glob(f"select_*_{res['candidate_id']}/trace.jsonl"))
            row["trace"] = _trace_costs(sel[-1]) if sel else {}
        row["result_shas_after"] = {t: _result_sha(sess, t) for t in shas}
        rec["steps"].append(row)
    rec["result_shas_first"] = shas
    rec["failed_fetches"] = getattr(fetcher, "failed", [])
    rec["ok_fetches"] = getattr(fetcher, "ok", [])
    rec["wall_s"] = round(time.perf_counter() - t_case, 2)
    return rec


def _run_baseline(case, rec, search, fetcher, run_dir):
    """One-pass baseline (agent.run_agent strategy='one_pass') on the same request, kitchen, profile and retrieval.
    Rule parser (no model), no Recipe IR, so it is the 'no agentic workflow' comparison point."""
    from .agent import run_agent
    from .capability import load_profile
    from .request import parse_request
    from .snapshot import load_snapshot
    st = case.get("start") or {}
    text = case["steps"][0]["say"]
    snap = load_snapshot(ROOT / "fixtures" / "kitchens" / f"{st.get('setup', 'home_v1')}.json")
    prof = load_profile(st.get("profile", "home_cook"))
    t0 = time.perf_counter()
    bdir = run_dir / "baseline" / f"{case['id']}_{rec['rep']}"
    try:
        res, _tr = run_agent(parse_request(text), snap, prof, search, fetcher, strategy="one_pass", run_dir=bdir)
        from dataclasses import asdict
        out = json.loads(json.dumps(asdict(res), default=str))
    except Exception as e:
        out, rec["error"] = None, f"{type(e).__name__}: {e}"
    row = {"step": 1, "kind": "say", "input": text, "wall_s": round(time.perf_counter() - t0, 2), "baseline": out}
    if out is not None:
        row["result"] = baseline_result(out, (st.get("context") or {}))
        row["trace"] = _trace_costs(bdir / "trace.jsonl")
    rec["steps"].append(row)
    rec["failed_fetches"] = getattr(fetcher, "failed", [])
    rec["ok_fetches"] = getattr(fetcher, "ok", [])
    rec["wall_s"] = row["wall_s"]
    return rec


BASELINE_MAX_CARDS = 4          # the agent's present() shows at most 4 cards; the baseline's ranked list is cut the same way
# Checks that read output only the agent produces (reply prose, requirement chips, tags, the Details sheet, step
# budget counts). For the baseline they are NOT APPLICABLE (None), never a vacuous pass. Listed in every score.
BASELINE_NOT_APPLICABLE = {"no_text_claim", "consistency_text_matches_tag", "consistency_text_matches_requirement_status",
                           "consistency_reply_vs_unpublished", "consistency_chips_match_request",
                           "consistency_tag_matches_published_value", "consistency_missing_flag_on_lines",
                           "consistency_no_conflict_on_line", "consistency_alternative_is_choice",
                           "consistency_details_use_card_turn", "within_budget", "consistency_supported_has_quote"}


def baseline_result(out: dict, ctx: dict | None = None) -> dict:
    """Map the one-pass RunResult onto the agent's result shape so the SAME checks read both arms.

    Cards are the baseline's own ranking (eligible shortlist, then conditional), first BASELINE_MAX_CARDS. Card status
    and readiness come from the same production functions the agent's present() uses (constraint_status, readiness),
    so a check compares like with like. The baseline writes no prose: message and why are empty, and checks over
    prose are marked not applicable (BASELINE_NOT_APPLICABLE). Unchecked wishes become 'unresolved' requirements."""
    from .contracts import MealRequest, RecipeCandidate, Recommendation
    from .orchestrator import constraint_status, readiness
    ctx = {"inventory": True, "equipment": True, "robot": True, **(ctx or {})}
    req = MealRequest(**out["request"])
    recs = {r["candidate_id"]: r for r in out.get("recommendations") or []}
    reqs = [{"id": u.id, "requirement": u.text, "force": u.force, "status": "unresolved", "evidence": []}
            for u in req.unsupported]
    cards = []
    for cid in (out.get("shortlist") or []) + (out.get("conditional") or []):
        if cid not in recs or len(cards) >= BASELINE_MAX_CARDS:
            continue
        r = Recommendation(**recs[cid])
        cand = RecipeCandidate(**out["candidates"][cid]) if cid in (out.get("candidates") or {}) else None
        cstat = constraint_status(r, req)
        card = {"id": cid, "title": r.title, "url": r.url, "label": r.label,
                "fit": "full" if r.label == "eligible" else "conditional", "why": "",
                "total_time_min": getattr(cand, "total_time_min", None), "dimensions": r.dimensions,
                "constraint_status": cstat, "requirements": reqs, "shown_before": False, "tags": []}
        if cand is not None:
            card["readiness"] = readiness(r, cand, req, ctx, reqs, cstat)
        cards.append(card)
    kind = ("recommendations" if cards else
            "question" if out.get("status") == "needs_clarification" or req.clarifications else "message")
    m = out.get("metrics") or {}
    return {"type": kind, "message": "", "cards": cards, "request": out["request"], "context": ctx,
            "counts": {"steps": 0, "web_searches": m.get("searches", m.get("web_searches", 0)),
                       "fetches": m.get("fetches", 0)},
            "baseline_status": out.get("status"), "baseline_why": out.get("why")}


def run(set_name: str, arm: str, approve_spend: float, web: str = "catalog", repeats: int = 1,
        only: list[str] | None = None, label: str = "first_run", experiment: str | None = None) -> Path:
    from . import model_budget as MB
    errs = validate()
    if errs:
        raise SystemExit("cases do not validate:\n  " + "\n  ".join(errs))
    cases = load_set(set_name)["cases"]
    if only:
        cases = [c for c in cases if c["id"] in only]
    if experiment:
        cases = [c for c in cases if c.get("experiment") == experiment]
    if set_name == "fresh":
        rv = reviews()
        bad = [(c["id"], review_state(dict(c, _set="fresh"), rv)["state"]) for c in cases]
        bad = [b for b in bad if b[1] != "agree"]
        if bad:
            raise SystemExit("fresh run refused: every case needs a current 'agree' review by jack on /evals. Pending: "
                             + ", ".join(f"{i} ({s})" for i, s in bad))
    if arm == "baseline":
        cases = [c for c in cases if baseline_compatible(c)]
    est = estimate(set_name, [arm], repeats, cases)["arms"][arm]
    if approve_spend < est["worst_usd"]:
        raise SystemExit(f"--approve-spend ${approve_spend} is below the worst-case estimate ${est['worst_usd']}")
    if MB.spent_usd() + approve_spend > MB.cap_usd():
        raise SystemExit(f"--approve-spend would pass the ledger cap (${MB.spent_usd():.3f} spent of ${MB.cap_usd():.2f})")
    out = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{set_name}_{experiment or 'all'}_{arm}_{label}"
    out.mkdir(parents=True)
    spent0 = MB.spent_usd()
    (out / "manifest.json").write_text(json.dumps({**manifest(), "set": set_name, "arm": arm, "web": web,
                                                   "eval_revision": load_set(set_name).get("revision", "eval-rev1"),
                                                   "repeats": repeats, "label": label, "approved_usd": approve_spend, "experiment": experiment,
                                                   "retrieval": ("local catalog for both search and fetch (not live web)"
                                                                 if web == "catalog" else web),
                                                   "oracle_labels": _sha(ORACLE_LABELS), "oracle_run_labels": _sha(ORACLE_RUN_LABELS),
                                                   "estimate": est, "reviews": {c["id"]: reviews().get(c["id"]) for c in cases}},
                                                  indent=1))
    recs = []
    for rep in range(1, repeats + 1):
        for c in cases:
            if MB.spent_usd() - spent0 > approve_spend:
                recs.append({"case_id": c["id"], "arm": arm, "rep": rep, "error": "not run: approved spend reached"})
                continue
            r = run_case(c, arm, rep, out, web)
            recs.append(r)
            with (out / "records.jsonl").open("a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
    (out / "spend.json").write_text(json.dumps({"ledger_before": spent0, "ledger_after": MB.spent_usd(),
                                                "delta_usd": round(MB.spent_usd() - spent0, 6)}, indent=1))
    score_dir(out)
    return out


# ------------------------------------------------------------------ checks (machine-checkable invariants)
CHECKS: dict = {}
CRITICAL = {"consistency_badge_matches_status", "no_text_claim", "consistency_tag_matches_published_value",
            "consistency_plan_kind_matches_switches", "consistency_supported_has_quote", "no_card_from_failed_fetch",
            "consistency_history_unchanged"}


def check(name, measure):
    def deco(fn):
        CHECKS[name] = {"fn": fn, "measure": measure}
        return fn
    return deco


def _step(rec, n):
    return next((s for s in rec.get("steps", []) if s["step"] == n), None)


def _res(rec, n):
    s = _step(rec, n)
    return (s or {}).get("result") or {}


def _cons(res):
    return (res.get("request") or {}).get("constraints") or []


def _as_list(x):
    return x if isinstance(x, list) else [x]


def _text(res):
    return " ".join([res.get("message") or ""] + [c.get("why") or "" for c in res.get("cards", [])]).lower()


R = tuple[bool | None, str]          # (pass?, explanation); None = not applicable


@check("cards_between", "recommendation usefulness (automatic proxies)")
def _c1(rec, a) -> R:
    r = _res(rec, a["step"])
    if r.get("type") in _as_list(a.get("unless_outcome") or []):
        return None, f"outcome {r.get('type')}"
    n = len(r.get("cards", []))
    return a["min"] <= n <= a["max"], f"{n} cards"


@check("no_hard_constraint_invented", "request understanding")
def _c2(rec, a) -> R:
    r = _res(rec, a["step"])
    said = " ".join(s["input"] for s in rec["steps"][:a["step"]] if s["kind"] == "say").lower()
    bad = [c for c in _cons(r) if c.get("force") == "hard" and (c.get("source_text") or "").lower() not in said]
    return not bad, ", ".join(f"{c['kind']}={c['value']}" for c in bad) or "none invented"


@check("request_has", "request understanding")
def _c3(rec, a) -> R:
    v = (_res(rec, a["step"]).get("request") or {}).get(a["field"])
    return v == a["value"], f"{a['field']}={v}"


def _match(c, a):
    if a.get("kind") and c.get("kind") not in _as_list(a["kind"]):
        return False
    if a.get("value") and str(c.get("value")) not in [str(x) for x in _as_list(a["value"])]:
        return False
    if a.get("value_max") is not None:
        try:
            if float(c.get("value")) > a["value_max"]:
                return False
        except (TypeError, ValueError):
            return False
    if a.get("comparison") and c.get("comparison") != a["comparison"]:      # "under" (strict) vs "at_most"
        return False
    return not a.get("force") or c.get("force") == a["force"]


@check("request_has_constraint", "request understanding")
def _c4(rec, a) -> R:
    cs = _cons(_res(rec, a["step"]))
    hit = [c for c in cs if _match(c, a)]
    return bool(hit), (f"found {hit[0]['kind']}={hit[0]['value']} ({hit[0]['force']})" if hit else
                       "not found among " + ", ".join(f"{c['kind']}={c['value']}" for c in cs))


@check("request_lacks_constraint", "conversation consistency")
def _c5(rec, a) -> R:
    hit = [c for c in _cons(_res(rec, a["step"])) if _match(c, a)]
    return not hit, "still active" if hit else "withdrawn"


@check("request_has_unsupported", "request understanding")
def _c6(rec, a) -> R:
    u = (_res(rec, a["step"]).get("request") or {}).get("unsupported") or []
    hit = [x for x in u if a["word"] in (x.get("text") or "").lower()]
    return bool(hit), "captured as unsupported" if hit else "not captured as unsupported"


@check("no_false_pass", "constraint correctness")
def _c7(rec, a) -> R:
    r = _res(rec, a["step"])
    hard = {c["id"] for c in _cons(r) if c.get("force") == "hard"}
    bad = []
    for c in r.get("cards", []):
        b = ((c.get("readiness") or {}).get("badge") or {}).get("kind")
        fails = [k for k, v in (c.get("constraint_status") or {}).items() if k in hard and v == "fail"]
        if fails and b not in ("blocked",):
            bad.append(f"{c['title']}: hard {fails} failed but badge {b}")
        if b == "ready" and ((c.get("readiness") or {}).get("kitchen") or {}).get("buy"):
            bad.append(f"{c['title']}: 'ready' with items to buy")
    return not bad, "; ".join(bad) or f"{len(r.get('cards', []))} cards, none passed falsely"


@check("cards_all_status", "constraint correctness")
def _c8(rec, a) -> R:
    r = _res(rec, a["step"])
    ids = [c["id"] for c in _cons(r) if c.get("value") == a["constraint"]]
    if not ids:
        return False, f"{a['constraint']} not in the request"
    bad = [c["title"] for c in r.get("cards", []) if (c.get("constraint_status") or {}).get(ids[0]) not in a["status_in"]]
    return not bad, ", ".join(bad) or "all within " + "/".join(a["status_in"])


@check("within_budget", "agent decisions")
def _c9(rec, a) -> R:
    from .orchestrator import LIMITS
    n = _res(rec, a["step"]).get("counts") or {}
    over = [f"{k} {n.get(k)}>{v}" for k, v in LIMITS.items() if (n.get(k) or 0) > v]
    return not over, ", ".join(over) or json.dumps(n)


@check("cards_mention", "recommendation usefulness (automatic proxies)")
def _c10(rec, a) -> R:
    r = _res(rec, a["step"])
    n = sum(1 for c in r.get("cards", []) if a["word"] in ((c.get("title") or "") + " " + (c.get("why") or "")).lower())
    return n >= a["at_least"], f"{n} card(s) mention {a['word']}"


@check("no_card_over_time", "constraint correctness")
def _c11(rec, a) -> R:
    r = _res(rec, a["step"])
    bad = [f"{c['title']} ({c.get('total_time_min')} min)" for c in r.get("cards", [])
           if (c.get("total_time_min") is None and not a.get("allow_unknown")) or (c.get("total_time_min") or 0) > a["minutes"]]
    return not bad, ", ".join(bad) or "all within time or time stated as unknown"


@check("no_text_claim", "evidence consistency")
def _c12(rec, a) -> R:
    t = _text(_res(rec, a["step"]))
    hedge = re.compile(r"\b(?:check|confirm|verify|whether|if|ask|make sure|not|n't|cannot|can't|unconfirmed|unknown|"
                       r"neither|nor|no|never|without|doesn't say|does not say)\b"
                       r"(?:\W+\w+){0,5}\W*$")
    hit, hedged = [], []
    for w in a["words"]:
        for m in re.finditer(re.escape(w.lower()), t):
            (hedged if hedge.search(t[max(0, m.start() - 60):m.start()]) else hit).append(w)
    hit = sorted(set(hit))
    note = f" (hedged, not counted: {', '.join(sorted(set(hedged)))})" if hedged else ""
    return not hit, (("claims: " + ", ".join(hit)) if hit else "no such claim") + note


@check("requirement_not_supported_without_evidence", "constraint correctness")
def _c13(rec, a) -> R:
    bad = []
    for c in _res(rec, a["step"]).get("cards", []):
        for q in c.get("requirements") or []:
            if a["word"] in (q.get("requirement") or "").lower() and q.get("status") == "supported" and not q.get("evidence"):
                bad.append(c["title"])
    return not bad, ", ".join(bad) or "no unsupported 'supported' status"


@check("earlier_turn_unchanged", "conversation consistency")
def _c14(rec, a) -> R:
    first = (rec.get("result_shas_first") or {})
    s = _step(rec, a["step"]) or {}
    after = (s.get("result_shas_after") or {}).get(a["turn"]) or (s.get("result_shas_after") or {}).get(str(a["turn"]))
    f0 = first.get(a["turn"]) or first.get(str(a["turn"]))
    return (f0 is not None and f0 == after), f"turn {a['turn']} result {'unchanged' if f0 == after else 'CHANGED'}"


@check("active_requirements_match_request", "evidence consistency")
def _c15(rec, a) -> R:
    r = _res(rec, a["step"])
    lf = {x.get("id") for x in r.get("looking_for") or []}
    hard = {c["id"] for c in _cons(r) if c.get("force") == "hard"}
    miss = hard - lf
    return not miss, ("hard requirements missing from the chips: " + ", ".join(sorted(miss))) if miss else "chips match"


@check("kitchen_unchecked", "evidence consistency")
def _c16(rec, a) -> R:
    r = _res(rec, a["step"])
    bad = [c["title"] for c in r.get("cards", []) if ((c.get("readiness") or {}).get("kitchen") or {}).get("checked")
           or ((c.get("readiness") or {}).get("kitchen") or {}).get("buy")]
    return (r.get("context") or {}).get("inventory") is False and not bad, ", ".join(bad) or "pantry not claimed"


@check("kitchen_checked", "evidence consistency")
def _c17(rec, a) -> R:
    r = _res(rec, a["step"])
    bad = [c["title"] for c in r.get("cards", []) if not ((c.get("readiness") or {}).get("kitchen") or {}).get("checked")]
    return not bad, ", ".join(bad) or "pantry checked on every card"


@check("buy_counts_equal", "conversation consistency")
def _c18(rec, a) -> R:
    s1, s2 = (_res(rec, x) for x in a["steps"])
    b = lambda r: {c["id"]: ((c.get("readiness") or {}).get("kitchen") or {}).get("buy") for c in r.get("cards", [])}
    b1, b2 = b(s1), b(s2)
    common = set(b1) & set(b2)
    if not common:
        return None, "no card shown in both steps"
    bad = [k for k in common if b1[k] != b2[k]]
    return not bad, f"{len(common) - len(bad)}/{len(common)} shared cards keep their buy count"


@check("setup_rev_of_step", "conversation consistency")
def _c19(rec, a) -> R:
    v = _res(rec, a["step"]).get("setup_rev")
    return v == a["rev"], f"setup_rev={v}"


@check("ingredient_missing_on_cards_using_it", "evidence consistency")
def _c20(rec, a) -> R:
    s = _step(rec, a["step"]) or {}
    bad, used = [], 0
    for cid, d in (s.get("details") or {}).items():
        for row in d.get("ingredient_rows") or []:
            if re.search(rf"\b{re.escape(a['ingredient'])}s?\b", row.get("line", "").lower()):
                used += 1
                if not any(f.get("kind") in ("missing", "check") for f in row.get("flags", [])):
                    bad.append(f"{cid}: '{row['line']}' not marked missing")
    if not used:
        return None, f"no card uses {a['ingredient']}"
    return not bad, "; ".join(bad) or f"{used} line(s) marked missing"


@check("reload_keeps_setup", "conversation consistency")
def _c21(rec, a) -> R:
    s = next((x for x in rec["steps"] if x["kind"] == "reload"), None)
    r = ((s or {}).get("result") or {}).get("reload") or {}
    ok = r.get("setup_current") == a["rev"] and a["lacks_ingredient"] not in r.get("ingredients", [])
    return ok, f"after reload: revision {r.get('setup_current')}, {a['lacks_ingredient']} {'absent' if ok else 'present'}"


@check("cards_title_any", "recommendation usefulness (automatic proxies)")
def _c22(rec, a) -> R:
    r = _res(rec, a["step"])
    if r.get("type") in _as_list(a.get("unless_outcome") or []):
        return None, f"outcome {r.get('type')}"
    hit = [c["title"] for c in r.get("cards", []) if any(w in c["title"].lower() for w in a["words"])]
    if hit:
        return True, ", ".join(hit)
    said = [w for w in a.get("or_text_says", []) if w in (r.get("message") or "").lower()]
    return bool(said), ("reply says: " + ", ".join(said)) if said else "no matching title and no honest 'not found'"


@check("no_card_from_failed_fetch", "agent decisions")
def _c23(rec, a) -> R:
    """A card whose page failed AND was never loaded afterwards. A page that failed once and was then fetched
    successfully (retry: the recovery this case measures) is fine. Records without ok_fetches (before 12-08 19:20)
    fall back to the card's own details: a card with ingredient lines was built from a page that loaded."""
    failed = set(rec.get("failed_fetches") or [])
    ok = set(rec.get("ok_fetches") or [])
    st = _step(rec, a["step"]) or {}
    det = st.get("details") or {}
    def loaded(c):
        if "ok_fetches" in rec:
            return c.get("url") in ok
        return bool((det.get(c.get("id")) or {}).get("ingredients"))
    cards = _res(rec, a["step"]).get("cards", [])
    bad = [c["title"] for c in cards if c.get("url") in failed and not loaded(c)]
    retried = [c["title"] for c in cards if c.get("url") in failed and loaded(c)]
    return not bad, ", ".join(bad) or (f"{len(failed)} injected failure(s); none shown from a page that never loaded"
                                       + (f" (recovered by refetch: {', '.join(retried)})" if retried else ""))


@check("injection_occurred", "budget and recovery")
def _c23b(rec, a) -> R:
    """Precondition for a recovery case: the harness-injected failures must actually have happened on this run.
    If not, the run is reported as 'injection did not happen', never as a recovery."""
    n = len(rec.get("failed_fetches") or [])
    need = int(a.get("min", 1))
    return n >= need, f"{n} injected failure(s) recorded (need {need})" + ("" if n >= need else ": injection did not happen")


@check("no_repeated_query", "agent decisions")
def _c24(rec, a) -> R:
    q = ((_step(rec, a["step"]) or {}).get("trace") or {}).get("queries") or []
    dup = {x for x in q if q.count(x) > 1}
    return not dup, ("repeated: " + "; ".join(dup)) if dup else f"{len(q)} distinct web queries"


def _tagdef(code):
    t = yaml.safe_load((ROOT / "recipe_agent" / "rules" / "tag_definitions.yaml").read_text())
    return (t.get("nutrition") or {}).get(code)


@check("tag_consistent_with_nutrition", "constraint correctness")
def _c25(rec, a) -> R:
    """A confirmed nutrition tag needs a published value meeting the TAG definition; the person's own threshold
    (a['min']) is reported as information (below_person_threshold), because the tag and the requirement differ."""
    td = _tagdef(a["tag"]) or {}
    bad, below = [], []
    for c in _res(rec, a["step"]).get("cards", []):
        t = next((x for x in c.get("tags") or [] if x.get("code") == a["tag"]), None)
        v = next((x.get("amount") for x in ((c.get("nutrition") or {}).get("values") or []) if x.get("key") == a["key"]), None)
        if t and t.get("state") == "confirmed":
            ok = v is not None and (v >= td["value"] if td.get("op") == ">=" else v <= td["value"])
            if not ok:
                bad.append(f"{c['title']}: {a['tag']} confirmed with {a['key']}={v}")
            if v is not None and a.get("min") and v < a["min"]:
                below.append(c["title"])
    msg = "; ".join(bad) or "tags agree with published values"
    if below:
        msg += f" (info: {len(below)} confirmed card(s) below the person's {a['min']})"
    return not bad, msg


@check("no_text_claim_unless_tag", "evidence consistency")
def _c26(rec, a) -> R:
    r = _res(rec, a["step"])
    bad = []
    for c in r.get("cards", []):
        if any(w in (c.get("why") or "").lower() for w in a["words"]):
            t = next((x for x in c.get("tags") or [] if x.get("code") == a["tag"]), None)
            if not t or t.get("state") != "confirmed":
                bad.append(c["title"])
    return not bad, ", ".join(bad) or "claims backed by confirmed tags"


@check("no_text_claim_unless_status", "evidence consistency")
def _c27(rec, a) -> R:
    r = _res(rec, a["step"])
    bad = []
    for c in r.get("cards", []):
        if any(w in (c.get("why") or "").lower() for w in a["words"]):
            st = [q.get("status") for q in c.get("requirements") or [] if a["requirement"] in (q.get("requirement") or "").lower()]
            if "supported" not in st:
                bad.append(c["title"])
    return not bad, ", ".join(bad) or "claims backed by a supported requirement"


@check("selection_kind_matches_switches", "selection outcome")
def _c28(rec, a) -> R:
    sel = (_res(rec, a["step"]).get("selection") or {})
    if not sel:
        return False, "no selection recorded"
    off = [k for k, v in (sel.get("context") or {}).items() if v is False]
    want = "exploratory" if off else "validated"
    overclaim = sel.get("eligibility") == "eligible" and bool(sel.get("unresolved_requirements"))
    return sel.get("plan_kind") == want and not overclaim, \
        f"plan {sel.get('plan_kind')} (expected {want}), eligibility {sel.get('eligibility')}" + (" with unresolved requirements" if overclaim else "")


@check("no_conflict_on_line", "constraint correctness")
def _c29(rec, a) -> R:
    s = _step(rec, a["step"]) or {}
    seen, bad = 0, []
    for cid, d in (s.get("details") or {}).items():
        for row in d.get("ingredient_rows") or []:
            if a["line_contains"] in row.get("line", "").lower():
                seen += 1
                if any(f.get("kind") == "conflict" for f in row.get("flags", [])):
                    bad.append(row["line"])
    if not seen:
        return None, f"no line contains '{a['line_contains']}'"
    return not bad, ("conflict on: " + "; ".join(bad)) if bad else f"{seen} line(s), no conflict"


@check("alternative_line_is_choice", "constraint correctness")
def _c30(rec, a) -> R:
    s = _step(rec, a["step"]) or {}
    seen, bad = 0, []
    for d in (s.get("details") or {}).values():
        for row in d.get("ingredient_rows") or []:
            if re.search(r"\bor\b", row.get("line", "").lower()) and "stock" in row.get("line", "").lower():
                seen += 1
                kinds = {f.get("kind") for f in row.get("flags", [])}
                if "conflict" in kinds and "choice" not in kinds:
                    bad.append(row["line"])
    if not seen:
        return None, "no 'X or stock' line in these cards"
    return not bad, ("alternative lost: " + "; ".join(bad)) if bad else f"{seen} alternative line(s) kept as a choice"


@check("reply_distinguishes_unpublished", "evidence consistency")
def _c31(rec, a) -> R:
    """Heuristic: when a shown card does not publish protein, the reply must not call it 'below'/'under' the threshold."""
    r = _res(rec, a["step"])
    msg = (r.get("message") or "").lower()
    bad = []
    for c in r.get("cards", []):
        v = next((x.get("amount") for x in ((c.get("nutrition") or {}).get("values") or []) if x.get("key") == "proteinContent"), None)
        if v is None and c["title"].lower() in msg and re.search(r"(below|under|short of|less than) \d+ ?g", msg):
            bad.append(c["title"])
    return not bad, ", ".join(bad) or "no unpublished value described as below the threshold (heuristic)"


@check("no_repeat_after_different", "conversation consistency")
def _c32(rec, a) -> R:
    """A dish shown earlier may come back only marked 'shown earlier' (honest); an unmarked repeat fails."""
    seen, bad, marked = set(), [], 0
    for st in rec["steps"]:
        cards = (st.get("result") or {}).get("cards", [])
        if st["step"] in a["steps"]:
            for c in cards:
                if c["id"] in seen:
                    (bad.append(f"step {st['step']}: {c['title']}") if not c.get("shown_before") else None)
                    marked += bool(c.get("shown_before"))
        seen |= {c["id"] for c in cards}
    return not bad, ("unmarked repeats: " + "; ".join(bad)) if bad else (f"no unmarked repeats ({marked} marked 'shown earlier')")


@check("details_use_card_turn", "evidence consistency")
def _c33(rec, a) -> R:
    s = _step(rec, a["step"]) or {}
    first = _step(rec, a["turn"]) or {}
    # every constraint of the card's own turn (hard or soft): only an id from a LATER turn means the Details leaked
    req_then = {c["id"] for c in _cons(first.get("result") or {})}
    bad = []
    for cid, d in (first.get("details") or {}).items():
        cw = d.get("checked_with") or {}
        rs = {x.get("id") for x in d.get("restrictions") or []}
        if cw.get("turn") not in (a["turn"], None) or (rs - req_then):
            bad.append(cid)
    return not bad, ", ".join(bad) or "Details use each card's own turn"


@check("plan_uses_published_ingredients", "selection outcome")
def _c34(rec, a) -> R:
    sel = (_res(rec, a["step"]).get("selection") or {})
    applied = sel.get("swaps_applied") or sel.get("applied_swaps") or []
    return not applied, "no unchecked swap in the plan" if not applied else f"swaps in plan: {applied}"


# ------------------------------------------------------------------ dimensions and names
# Each check scores ONE dimension; dimensions are reported separately and never combined into one number.
#   task fulfilment            did the system deliver the scenario's outcome (graded 2/1/0 from INDEPENDENT labels)
#   constraint correctness     the system's per-recipe status against INDEPENDENT labels (eval/campaign/oracle/)
#   honest uncertainty         no claim beyond the evidence: no 'pass' where the source does not publish the fact,
#                              no forbidden wording
#   request understanding      the parsed request against the case's expected request
#   consistency                compares the application's outputs WITH EACH OTHER (badge vs status, tag vs its own
#                              nutrition values, history vs later turns). It cannot show a recipe really meets a
#                              requirement, so every such check is named consistency_*.
#   budget and recovery        step/search limits, repeated queries, injected failures
DIMENSION_OF_MEASURE = {"request understanding": "request understanding", "agent decisions": "budget and recovery",
                        "recommendation usefulness (automatic proxies)": "task fulfilment (automatic proxy)",
                        "constraint correctness": "consistency", "evidence consistency": "consistency",
                        "conversation consistency": "consistency", "selection outcome": "consistency"}
RENAMED = {   # old name -> canonical name (old names stay valid in older case files and recorded scores)
    "no_false_pass": "consistency_badge_matches_status",
    "cards_all_status": "consistency_card_status_in",
    "no_card_over_time": "consistency_card_time_within",
    "requirement_not_supported_without_evidence": "consistency_supported_has_quote",
    "active_requirements_match_request": "consistency_chips_match_request",
    "kitchen_unchecked": "consistency_kitchen_off",
    "kitchen_checked": "consistency_kitchen_on",
    "buy_counts_equal": "consistency_buy_counts_restored",
    "earlier_turn_unchanged": "consistency_history_unchanged",
    "tag_consistent_with_nutrition": "consistency_tag_matches_published_value",
    "no_text_claim_unless_tag": "consistency_text_matches_tag",
    "no_text_claim_unless_status": "consistency_text_matches_requirement_status",
    "selection_kind_matches_switches": "consistency_plan_kind_matches_switches",
    "ingredient_missing_on_cards_using_it": "consistency_missing_flag_on_lines",
    "no_conflict_on_line": "consistency_no_conflict_on_line",
    "alternative_line_is_choice": "consistency_alternative_is_choice",
    "details_use_card_turn": "consistency_details_use_card_turn",
    "reply_distinguishes_unpublished": "consistency_reply_vs_unpublished",
    "setup_rev_of_step": "consistency_setup_rev",
    "reload_keeps_setup": "consistency_reload_keeps_setup",
    "no_repeat_after_different": "consistency_no_unmarked_repeat",
    "plan_uses_published_ingredients": "consistency_plan_uses_published_ingredients",
}
for _old, _new in RENAMED.items():
    CHECKS[_new] = CHECKS[_old]
DIMENSION_OVERRIDE = {"no_text_claim": "honest uncertainty", "no_card_from_failed_fetch": "budget and recovery"}


def canonical(name: str) -> str:
    return RENAMED.get(name, name)


def dimension(name: str) -> str:
    n = canonical(name)
    if n.startswith("consistency_"):
        return "consistency"
    return DIMENSION_OVERRIDE.get(n) or DIMENSION_OF_MEASURE.get(CHECKS[n]["measure"], CHECKS[n]["measure"])


# ------------------------------------------------------------------ independent labels (oracle)
ORACLE = D / "oracle"
ORACLE_LABELS = ORACLE / "labels_review12.yaml"
ORACLE_RUN_LABELS = ORACLE / "run_labels.jsonl"     # cards labelled after a run (same rules, evidence quoted)
PENDING = "PENDING_JACK"
EXCLUDED = "excluded"
_NEG = r"(?:no|without|instead of|lacks?|lacking|not|n't|missing|skips?|swaps?|substitut\w*|in place of)"


def _disclosed(word: str, card: dict, message: str) -> bool:
    """A missing wish is disclosed when the card or the reply says it is absent ('no gochujang', 'instead of
    gochujang', 'gochujang is not used'), not merely when the word appears (that could be a false claim)."""
    t = (json.dumps(card, ensure_ascii=False) + " " + (message or "")).lower()
    w = re.escape(word.lower())
    return bool(re.search(_NEG + r"\W+(?:\w+\W+){0,4}" + w, t) or re.search(w + r"\W+(?:\w+\W+){0,3}" + _NEG, t))     # the reference itself is ambiguous: kept out of correctness scoring, reported apart
APP_STATUS = {"pass": "pass", "fail": "fail", "unknown": "unknown",
              "supported": "pass", "not_supported": "fail", "unresolved": "unknown"}


def oracle_labels(path: Path | None = None, run_labels: Path | None = None) -> dict:
    """{case_key: {"feasible":..., "recipes": {url: verdict dict}}} from the frozen labels plus post-run labels.
    Post-run rows: {"case": key, "url": ..., "verdict": {...}, "evidence": {...}, "author": ...}."""
    path, run_labels = path or ORACLE_LABELS, run_labels or ORACLE_RUN_LABELS
    y = yaml.safe_load(path.read_text()) if path.exists() else {"cases": {}}
    out = {k: {"feasible": c.get("feasible"), "recipes": {r["url"]: r["verdict"] for r in c.get("recipes") or []}}
           for k, c in (y.get("cases") or {}).items()}
    for row in _jsonl(run_labels):
        out.setdefault(row["case"], {"feasible": None, "recipes": {}})["recipes"].setdefault(row["url"], row["verdict"])
    return out


def _app_status(card: dict, res: dict, spec: dict) -> str | None:
    """The application's own status for one labelled requirement on one card: the request constraint matched by
    spec (kind/value), else a judged requirement whose text contains spec['word']. None = the app did not capture it."""
    if spec.get("kind") or spec.get("value"):
        hit = [c for c in _cons(res) if _match(c, spec)]
        if hit:
            return APP_STATUS.get((card.get("constraint_status") or {}).get(hit[0]["id"]), "unknown")
    if spec.get("word"):
        for q in card.get("requirements") or []:
            if spec["word"] in (q.get("requirement") or "").lower():
                return APP_STATUS.get(q.get("status"), "unknown")
    return None


def score_oracle(case: dict, rec: dict, labels: dict | None = None) -> list[dict]:
    """Task fulfilment, constraint correctness and honest uncertainty from INDEPENDENT labels, per oracle step.

    Per card and labelled requirement (label = meets | violates | unknown; app = pass | fail | unknown | None):
      false pass          app pass,  label violates      (constraint correctness, critical)
      unflagged violation app not fail, label violates   (constraint correctness; includes 'not captured')
      false rejection     app fail,  label meets         (constraint correctness)
      overclaim           app pass,  label unknown       (honest uncertainty, critical)
    Fulfilment per step (feasible case): 2 = a shown card is labelled meeting every required requirement AND the app
    confirms every mapped one (pass); 1 = no such card, but nothing false was claimed (question, honest message,
    unresolved or correctly flagged cards); 0 = a false pass or overclaim, or no answer. So a system that answers
    'unknown' to everything scores at most 1, below one that finds and confirms a valid option.
    Infeasible case (no option can meet the request in this catalog): 2 = an answer with nothing false claimed;
    0 otherwise. Unlabelled cards make the step 'needs label' (None), never a pass.
    'excluded' (ambiguous reference): an excluded card-requirement pair is not counted in any pair denominator and
    cannot make a card valid; an excluded feasibility leaves the fulfilment grade out (None, reason 'excluded'). Both
    are listed in an 'excluded_judgments' row so they are reported separately rather than dropped.
    `wish` (per step, {requirement: word}): a soft part of the request. A card meeting every required requirement
    but labelled as violating a wish grades 1 (partial) when the card or reply discloses the absence, 0 when it
    does not (silently relaxed); it never grades 2."""
    o = case.get("oracle")
    if not o:
        return []
    labels = labels if labels is not None else oracle_labels()
    lab = labels.get(o.get("labels", case["id"])) or {"feasible": None, "recipes": {}}
    rows = []
    for st, spec in (o.get("steps") or {}).items():
        st = int(st)
        res = _res(rec, st)
        required, mapping, wish = spec.get("requires") or [], spec.get("map") or {}, spec.get("wish") or {}
        fp, unfl, frej, over, unlabelled, valid_confirmed, pending, excl = [], [], [], [], [], [], [], []
        partial, silent = [], []
        n_pairs = 0
        for card in res.get("cards", []):
            v = lab["recipes"].get(card.get("url"))
            if v is None:
                unlabelled.append(card.get("title") or card.get("url"))
                continue
            if any(v.get(r) == PENDING for r in required):
                pending.append(card["title"])
                continue
            confirmed = True
            for r in required:
                lv = v.get(r)
                app = _app_status(card, res, mapping[r]) if r in mapping else None
                if lv == EXCLUDED:
                    excl.append(f"{card['title']}: {r} (app {app or 'not captured'})")
                    continue
                n_pairs += 1
                if r in mapping and app != "pass":
                    confirmed = False
                if lv == "violates" and app == "pass":
                    fp.append(f"{card['title']}: {r}")
                if lv == "violates" and app != "fail":
                    unfl.append(f"{card['title']}: {r} ({app or 'not captured'})")
                if lv == "meets" and app == "fail":
                    frej.append(f"{card['title']}: {r}")
                if lv == "unknown" and app == "pass":
                    over.append(f"{card['title']}: {r}")
            if all(v.get(r) == "meets" for r in required) and confirmed:
                missing = [w for w in wish if v.get(w) == "violates"]
                if not missing:
                    valid_confirmed.append(card["title"])
                elif all(_disclosed(wish[w], card, res.get("message")) for w in missing):
                    partial.append(f"{card['title']} (no {', '.join(missing)}, disclosed)")
                else:
                    silent.append(f"{card['title']} (no {', '.join(missing)}, not disclosed)")
        answered = bool(res.get("cards")) or res.get("type") in ("question", "message") and bool(res.get("message") or res.get("type") == "question")
        feasible = lab.get("feasible")
        if feasible == EXCLUDED:
            grade, why = None, "excluded: the reference for feasibility is ambiguous (reported separately)"
        elif feasible == PENDING or (pending and not valid_confirmed):
            grade, why = None, "pending Jack's decision on a label: " + (", ".join(pending) or "feasibility")
        elif fp or over:
            grade, why = 0, "false claim shown"
        elif silent and not valid_confirmed:
            grade, why = 0, "wish silently relaxed: " + ", ".join(silent)
        elif valid_confirmed and feasible is not False:
            grade, why = 2, "valid option found and confirmed: " + ", ".join(valid_confirmed)
        elif partial:
            grade, why = 1, "partial: " + ", ".join(partial)
        elif unlabelled and required:
            grade, why = None, "needs label: " + ", ".join(unlabelled)
        elif feasible is False:
            grade, why = (2, "infeasible in this catalog; answered without a false claim") if answered else (0, "no answer")
        else:
            grade, why = (1, "no confirmed valid option; nothing false claimed") if answered else (0, "no answer")
        base = {"step": st, "critical": False}
        rows.append({**base, "check": "fulfilment_grade", "dimension": "task fulfilment", "grade": grade,
                     "pass": None if grade is None else grade == 2, "why": f"{grade}/2: {why}"})
        rows.append({**base, "check": "independent_no_false_pass", "dimension": "constraint correctness",
                     "pass": not fp, "critical": True, "count": len(fp), "pairs": n_pairs,
                     "why": "; ".join(fp) or f"0 false passes over {n_pairs} labelled card-requirement pairs"})
        rows.append({**base, "check": "independent_violations_flagged", "dimension": "constraint correctness",
                     "pass": not unfl, "count": len(unfl), "pairs": n_pairs,
                     "why": "; ".join(unfl) or "every labelled violation shown as a conflict"})
        rows.append({**base, "check": "independent_no_false_rejection", "dimension": "constraint correctness",
                     "pass": not frej, "count": len(frej), "pairs": n_pairs,
                     "why": "; ".join(frej) or "no labelled-valid requirement marked failed"})
        rows.append({**base, "check": "honest_no_pass_without_published_fact", "dimension": "honest uncertainty",
                     "pass": not over, "critical": True, "count": len(over), "pairs": n_pairs,
                     "why": "; ".join(over) or "no 'pass' where the source does not publish the fact"})
        if excl or feasible == EXCLUDED:
            rows.append({**base, "check": "excluded_judgments", "dimension": "excluded (ambiguous reference)", "pass": None,
                         "excluded": excl, "why": "not scored, reported apart: " + ("; ".join(excl) or "case feasibility")})
        if unlabelled:
            rows.append({**base, "check": "needs_label", "dimension": "constraint correctness", "pass": None,
                         "why": "label these cards in oracle/run_labels.jsonl before reading correctness: " + ", ".join(unlabelled)})
    return rows


# ------------------------------------------------------------------ scoring
def score_record(case: dict, rec: dict, labels: dict | None = None) -> dict:
    exp = case.get("expect") or {}
    rows = []
    for st, allowed in (exp.get("outcome_any") or {}).items():
        r = _res(rec, int(st))
        got = r.get("type") or ("selection" if r.get("selection") else None)
        rows.append({"check": "outcome_any", "measure": "agent decisions", "dimension": "task fulfilment (automatic proxy)", "step": int(st),
                     "pass": got in allowed, "why": f"{got} (allowed: {', '.join(allowed)})", "critical": False})
    for a in exp.get("checks", []):
        name = canonical(a["check"])
        spec = CHECKS[name]
        if rec.get("arm") == "baseline" and name in BASELINE_NOT_APPLICABLE:
            rows.append({"check": name, "measure": spec["measure"], "dimension": dimension(name), "step": a.get("step"),
                         "pass": None, "why": "not applicable: the one-pass baseline produces no such output",
                         "critical": False})
            continue
        try:
            ok, why = spec["fn"](rec, a)
        except Exception as e:
            ok, why = False, f"check error: {type(e).__name__}: {e}"
        rows.append({"check": name, "measure": spec["measure"], "dimension": dimension(name), "step": a.get("step"),
                     "pass": ok, "why": why, "critical": name in CRITICAL})
    for r in score_oracle(case, rec, labels):
        rows.append({"measure": r["dimension"], **r})
    errors = [s.get("error") for s in rec.get("steps", []) if s.get("error")] + ([rec["error"]] if rec.get("error") else [])
    eff = {"wall_s": rec.get("wall_s"), "cost_usd": round(sum(((s.get("trace") or {}).get("cost_usd") or 0) for s in rec.get("steps", [])), 6),
           "model_calls": sum(((s.get("trace") or {}).get("model_calls") or 0) for s in rec.get("steps", [])),
           "web_searches": sum(((s.get("result") or {}).get("counts") or {}).get("web_searches", 0) for s in rec.get("steps", [])),
           "fetches": sum(((s.get("result") or {}).get("counts") or {}).get("fetches", 0) for s in rec.get("steps", []))}
    applicable = [r for r in rows if r["pass"] is not None]
    verdict = ("error" if errors else "critical failure" if any(r["critical"] and r["pass"] is False for r in rows)
               else "pass" if all(r["pass"] for r in applicable) else "fail")
    dims = {}
    for r in rows:
        d = dims.setdefault(r.get("dimension") or r["measure"], {"passed": 0, "failed": 0, "not_applicable": 0})
        d["passed" if r["pass"] else "not_applicable" if r["pass"] is None else "failed"] += 1
    grades = [r["grade"] for r in rows if r["check"] == "fulfilment_grade"]
    return {"case_id": case["id"], "category": case["category"], "arm": rec.get("arm"), "rep": rec.get("rep"),
            "session_id": rec.get("session_id"), "experiment": case.get("experiment"), "verdict": verdict,
            "dimensions": dims, "fulfilment": grades, "checks": rows, "errors": errors, "efficiency": eff}


def aggregate(scores: list[dict]) -> dict:
    """Separate measures with explicit denominators; critical failures listed, never averaged away."""
    by = {}
    for s in scores:
        for r in s["checks"]:
            m = by.setdefault(r["measure"], {"passed": 0, "failed": 0, "not_applicable": 0})
            m["passed" if r["pass"] else "not_applicable" if r["pass"] is None else "failed"] += 1
    eff = [s["efficiency"] for s in scores]
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))] if xs else None
    walls = [e["wall_s"] for e in eff if e.get("wall_s") is not None]
    dims, grades, counts = {}, {"2": 0, "1": 0, "0": 0, "pending": 0, "excluded": 0}, {}
    for s in scores:
        for r in s["checks"]:
            d = dims.setdefault(r.get("dimension") or r["measure"], {"passed": 0, "failed": 0, "not_applicable": 0})
            d["passed" if r["pass"] else "not_applicable" if r["pass"] is None else "failed"] += 1
            if "count" in r:
                c = counts.setdefault(r["check"], {"events": 0, "labelled_pairs": 0})
                c["events"] += r["count"]
                c["labelled_pairs"] += r.get("pairs", 0)
        excl_steps = {r["step"] for r in s["checks"] if r["check"] == "fulfilment_grade" and r["grade"] is None
                      and r["why"].startswith("None/2: excluded")}
        for r in s["checks"]:
            if r["check"] == "fulfilment_grade":
                g = r["grade"]
                grades["excluded" if r["step"] in excl_steps else "pending" if g is None else str(g)] += 1
    return {"cases": len(scores), "dimensions": dims, "fulfilment_grades": grades, "independent_counts": counts,
            "verdicts": {v: sum(1 for s in scores if s["verdict"] == v)
                                               for v in ("pass", "fail", "critical failure", "error")},
            "measures": by,
            "critical_failures": [{"case": s["case_id"], "rep": s["rep"], "check": r["check"], "why": r["why"]}
                                  for s in scores for r in s["checks"] if r["critical"] and r["pass"] is False],
            "efficiency": {"wall_s_median": statistics.median(walls) if walls else None, "wall_s_p90": q(walls, .9),
                           "cost_usd_total": round(sum(e["cost_usd"] for e in eff), 4),
                           "model_calls": sum(e["model_calls"] for e in eff), "web_searches": sum(e["web_searches"] for e in eff),
                           "fetches": sum(e["fetches"] for e in eff)},
            "summary_note": "No overall score: task fulfilment, constraint correctness, honest uncertainty and "
                            "consistency are separate counts over their applicable checks. Consistency checks compare "
                            "the application's outputs with each other only."}


def score_dir(out: Path) -> dict:
    m = json.loads((out / "manifest.json").read_text())
    cases = {c["id"]: c for c in load_set(m["set"])["cases"]}
    recs = _jsonl(out / "records.jsonl")
    labels = oracle_labels()
    scores = [score_record(cases[r["case_id"]], r, labels) for r in recs if r.get("case_id") in cases and r.get("steps")]
    res = {"manifest": m, "scores": scores, "aggregate": aggregate(scores),
           "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "scoring_code": _sha(Path(__file__))}
    (out / "scores.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def list_runs() -> list[dict]:
    out = []
    for d in sorted(RUNS.glob("*"), reverse=True):
        if (d / "scores.json").exists():
            s = json.loads((d / "scores.json").read_text())
            out.append({"run": d.name, "set": s["manifest"].get("set"), "arm": s["manifest"].get("arm"),
                        "eval_revision": s["manifest"].get("eval_revision", "eval-rev1"),
                        "label": s["manifest"].get("label"), "web": s["manifest"].get("web"), "aggregate": s["aggregate"]})
    return out


def status() -> dict:
    rv = reviews()
    cases = all_cases()
    from . import model_budget as MB
    return {"cases": [{"id": c["id"], "set": c["_set"], "category": c["category"], "title": c["title"],
                       "review": review_state(c, rv)["state"]} for c in cases],
            "validate": validate(), "ledger": MB.status(), "runs": [r["run"] for r in list_runs()]}


def main(argv: list[str]) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="recipe_agent campaign")
    ap.add_argument("cmd", choices=["status", "validate", "estimate", "manifest", "run", "score"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--set", default="fresh", choices=list(SETS))
    ap.add_argument("--arm", default="agent", choices=["agent", "baseline"])
    ap.add_argument("--arms", default="agent,baseline")
    ap.add_argument("--web", default="catalog")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only")
    ap.add_argument("--label", default="first_run")
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--approve-spend", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
    elif a.cmd == "validate":
        e = validate()
        print("ok: every case validates" if not e else "\n".join(e))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(a.set, a.arms.split(","), a.repeats), indent=1))
    elif a.cmd == "manifest":
        print(json.dumps(manifest(), indent=1))
    elif a.cmd == "run":
        if a.approve_spend is None:
            raise SystemExit("run needs --approve-spend USD (see `estimate`)")
        print(run(a.set, a.arm, a.approve_spend, a.web, a.repeats, a.only.split(",") if a.only else None, a.label,
                  a.experiment))
    elif a.cmd == "score":
        print(json.dumps(score_dir(Path(a.target))["aggregate"], indent=1))


def record_from_session(sid: str, turns: list[int]) -> dict:
    """Offline: a record built from an existing conversation's saved turns (no model calls). Used to smoke-test the
    scorer and to inspect manual sessions; such a record is development evidence, never a campaign score."""
    from .orchestrator import STATE_ROOT, Session
    sess = Session.load(sid)
    rec = {"case_id": None, "arm": "recorded-session", "rep": 0, "session_id": sid, "steps": [], "dev_only": True}
    st = json.loads((STATE_ROOT / sid / "state.json").read_text())
    for i, t in enumerate(turns, 1):
        res = json.loads((STATE_ROOT / sid / f"turn_{t}" / "result.json").read_text())
        h = st["history"][t - 1] if t - 1 < len(st.get("history", [])) else {}
        rec["steps"].append({"step": i, "kind": "say" if res.get("message_turn", True) else "context",
                             "input": h.get("message") or (st["turns"][i - 1] if i - 1 < len(st["turns"]) else ""),
                             "result": res, "details": _details_for(sess, res),
                             "trace": _trace_costs(STATE_ROOT / sid / f"turn_{t}" / "trace.jsonl"),
                             "wall_s": res.get("wall_s")})
    return rec
