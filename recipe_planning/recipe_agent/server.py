"""Local web UI backend (stdlib only): python -m recipe_agent serve  ->  http://127.0.0.1:8765

GET  /                       the trace view (static/index.html): every input, check, query and trace event
GET  /app                    the user view (static/app.html): ask, see recipe cards with photos and links
GET  /chat                   the conversational agent (static/chat.html; orchestrator.py)
GET  /flow                   engineering view of the agent: system map + run map (static/flow.html)
GET  /api/agent/session/<sid> | /api/agent/flow/<sid> | /api/agent/recipe/<sid>/<cid> | /api/agent/trace/<sid>/<n>
POST /api/agent/turn {session_id?, message, context?} | /api/agent/select {session_id, candidate_id}
POST /api/agent/context {session_id, context{inventory,equipment,robot}} -> recheck as an action turn
POST /api/agent/setup {session_id?, kitchen, profile | example} -> new setup revision (+ recheck action turn)
POST /api/agent/recheck {session_id, candidate_id, turn} -> an older card rechecked with the current setup
GET  /api/agent/setup[/<sid>] -> current setup, cook profiles (read-only facts), example setups, revisions
GET  /review                 parser-case review (static/review.html); POST /api/parser_review records Jack's click
GET  /api/presets            kitchens, profiles, examples, source modes, models, supplied URL list, scenario kinds
GET  /api/runs | /api/run/<id> | /api/job/<id> | /api/cases
POST /api/run                start a search run in the background -> {job, run_id}; poll /api/job/<job>
                             {request, followups?, snapshot (object), profile (name | object), strategy,
                              mode: fixture | urls | live, urls?: [..], llm?: model, gold_replay?, budget?}
POST /api/recheck            re-run the normal checks on a run's candidates against new inputs (no search)
                             {run_id, snapshot, profile}
POST /api/scenario           build SIMULATED inputs: {action: assume, flags{skills,equipment,quantities}} |
                             {action: generate, kind, seed, run_id, candidate_id} | {action: random, seed}
                             + {snapshot, profile} -> {snapshot, profile, description}
POST /api/select             recheck one candidate against the inputs in force NOW and write its handoff
                             {run_id, candidate_id, snapshot, profile}
POST /api/save_case          freeze a run as a manual regression case {run_id, name, expected}

Credentials stay in this process's environment (loaded from .env); the page only learns which keys exist.
Binds to localhost by default.
"""
from __future__ import annotations
import json
import yaml
import re
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .agent import Budget, recheck_candidates, run_agent
from .capability import available_profiles, load_profile
from .contracts import CapabilityProfile, MealRequest, RecipeCandidate, Recommendation
from .envfile import key_status, load_env
from .handoff import build_handoff
from .request import apply_structured, parse_request, update_request
from .snapshot import load_snapshot, normalize_snapshot
from .trace import Tracer
from .web import live_search_provider, make_providers, serpapi_account

LIVE_LABEL = {"serpapi": "SerpApi (Google results)", "brave": "Brave Search API",
              "duckduckgo": "DuckDuckGo keyless (often blocked)"}
from . import cases as C
from . import scenario as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIX = ROOT / "fixtures"
RUNS = ROOT / "runs" / "ui"
URLS_FILE = ROOT / "urls.txt"
LLM_DEFAULT = "openrouter:anthropic/claude-haiku-5.5"
EXAMPLES = [
    "I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two.",
    "A vegetarian soup for two, ready in under an hour",
    "Vegetarian Italian dinner for four, no mushrooms",
    "I have no restrictions, but my guest needs gluten-free food; we are sharing dinner for two. No oven.",
    "Vegan curry for four, ideally under 40 minutes",
    "Kosher dinner for 2",
]
JOBS: dict[str, dict] = {}
_CATALOG: dict = {"mtime": None, "entries": []}


def catalog_entries() -> list[dict]:
    from .catalog import ENTRIES, load_entries
    m = ENTRIES.stat().st_mtime if ENTRIES.exists() else None
    if m != _CATALOG["mtime"]:
        _CATALOG.update(mtime=m, entries=load_entries())
    return _CATALOG["entries"]


def presets() -> dict:
    kitchens = {p.stem: json.loads(p.read_text()) for p in sorted((FIX / "kitchens").glob("*.json"))}
    keys = key_status()
    from recipe_ir.config import DEFAULT_RECIPE_MODEL
    llm = ([LLM_DEFAULT] if keys["OPENROUTER_API_KEY"] else []) + ([DEFAULT_RECIPE_MODEL] if keys["OPENAI_API_KEY"] else [])
    urls = [u.strip() for u in URLS_FILE.read_text().splitlines()] if URLS_FILE.exists() else []
    from collections import Counter
    cat = catalog_entries()
    sites = Counter(e["site"].removeprefix("www.") for e in cat)
    modes = [{"id": "catalog", "label": f"Local recipe catalog ({len(cat)} real recipes from {len(sites)} sites; offline)",
              "count": len(cat), "sites": dict(sites)},
             {"id": "fixture", "label": "Fixture web (offline, synthetic .test pages)"},
             {"id": "urls", "label": "Supplied-URL mode (your URL list; no web search)"},
             {"id": "live", "label": "Web search: " + LIVE_LABEL[live_search_provider()], "provider": live_search_provider()}]
    return {"kitchens": kitchens, "profiles": available_profiles(), "examples": EXAMPLES, "modes": modes, "llm": llm,
            "keys": keys, "search_provider": {"live": live_search_provider(), "label": LIVE_LABEL[live_search_provider()]},
            "urls": [u for u in urls if u and not u.startswith("#")], "scenario_kinds": S.KINDS}


def _snapshot(body: dict, run_dir: Path | None = None):
    if isinstance(body.get("snapshot"), dict):
        return normalize_snapshot(body["snapshot"])
    if body.get("snapshot_preset"):
        return load_snapshot(FIX / "kitchens" / f"{body['snapshot_preset']}.json")
    if run_dir is not None:
        return load_snapshot(run_dir / "snapshot.json")
    return load_snapshot(FIX / "kitchens" / "home_v1.json")


def _profile(body: dict, snap) -> CapabilityProfile:
    p = body.get("profile")
    if isinstance(p, dict):
        return CapabilityProfile.model_validate(p)
    return load_profile(p or snap.capability_profile)


def _rid(tag: str) -> str:
    return time.strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:4]}_{tag}"


IR_MODEL = "openrouter:anthropic/claude-haiku-5.5"


def start_run(body: dict) -> dict:
    from .parsing import parse_conversation, parser_choice
    mode = body.get("mode", "fixture")
    run_id = _rid(f"{mode}_{body.get('strategy', 'loop')}")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    turns = [body["request"]] + [f for f in (body.get("followups") or []) if f and f.strip()]
    # fixture mode replays the offline test web: keep it model-free unless a parser is asked for explicitly
    parser = body.get("parser") or (parser_choice() if mode in ("live", "urls", "catalog") else "rules")
    req, parse_info = parse_conversation(turns, body.get("answers"), parser=parser, record_dir=run_dir / "cache" / "parse")
    snap = _snapshot(body)
    prof = _profile(body, snap)
    if mode == "urls":
        urls = [u.strip() for u in (body.get("urls") or []) if u.strip() and not u.strip().startswith("#")]
        if not urls:
            raise ValueError("supplied-URL mode needs at least one URL")
        search, fetcher = make_providers("live", FIX / "web", cache_dir=run_dir / "cache", urls=urls)
    elif mode == "live":
        search, fetcher = make_providers("live", FIX / "web", cache_dir=run_dir / "cache")
    elif mode == "catalog":
        from .catalog import CatalogFetcher, CatalogSearch
        from .web import Recorder
        cat = catalog_entries()
        if not cat:
            raise ValueError("the local catalog is empty: run `python -m recipe_agent catalog build`")
        rec = Recorder(CatalogSearch(cat), CatalogFetcher(cat), run_dir / "cache")
        search, fetcher = rec, rec
    else:
        search, fetcher = make_providers("fixture", FIX / "web", cache_dir=run_dir / "cache")
    interp = None
    shortlist = None
    use_ir = body.get("semantic", mode in ("live", "urls", "catalog"))
    if use_ir and not body.get("llm"):          # Recipe IR on the shortlist only (not on every page)
        from .llm import Interpreter
        shortlist = lambda record_dir: Interpreter(IR_MODEL, record_dir=record_dir)   # noqa: E731
    if body.get("llm"):
        from .llm import Interpreter
        interp = Interpreter(body["llm"], record_dir=run_dir / "cache" / "llm")
    elif body.get("gold_replay"):
        from .llm import gold_replay_interpreter
        interp = gold_replay_interpreter(ROOT)
    b = body.get("budget") or {}
    budget = Budget(**{k: v for k, v in b.items() if k in Budget.__dataclass_fields__})
    (run_dir / "request.json").write_text(req.model_dump_json(indent=1))
    (run_dir / "snapshot.json").write_text(snap.model_dump_json(indent=1))
    (run_dir / "profile.json").write_text(prof.model_dump_json(indent=1))
    (run_dir / "meta.json").write_text(json.dumps({"mode": mode, "urls": body.get("urls") if mode == "urls" else None,
                                                   "llm": body.get("llm"), "replay": False,
                                                   "search_provider": getattr(search, "name", "?"),
                                                   "parser": parse_info["parser"],
                                                   "semantic_extraction": IR_MODEL if shortlist else None}))
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "running", "run_id": run_id, "started": time.time(), "error": None, "llm": body.get("llm")}

    def work():
        try:
            run_agent(req, snap, prof, search, fetcher, strategy=body.get("strategy", "loop"), budget=budget,
                      interpreter=interp, run_dir=run_dir, run_id=run_id, parse_info=parse_info,
                      shortlist_extractor=shortlist, shortlist_k=int(body.get("shortlist_k", 3)),
                      progress=lambda p: JOBS[job].__setitem__("partial", p))
            JOBS[job]["status"] = "done"
        except Exception as e:                       # surfaced to the page; the trace keeps what happened before
            JOBS[job].update(status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])

    threading.Thread(target=work, daemon=True).start()
    return {"job": job, "run_id": run_id}


def job_status(job: str) -> dict:
    j = JOBS.get(job)
    if j is None:
        return {"status": "unknown"}
    tp = RUNS / j["run_id"] / "trace.jsonl"
    lines = tp.read_text().splitlines() if tp.exists() else []
    last_ev = json.loads(lines[-1]) if lines else None
    last = last_ev["summary"] if last_ev else "starting"
    if j["status"] == "running" and last_ev and last_ev["stage"] == "fetch" and j.get("llm"):
        last += f" → model extraction in progress ({j['llm']}; ~40 s per recipe)"
    out = {"status": j["status"], "run_id": j["run_id"], "events": len(lines), "last": last,
           "elapsed_s": round(time.time() - j["started"], 1), "error": j["error"]}
    if j["status"] == "running" and j.get("partial"):
        out["partial"] = j["partial"]             # preliminary cards, updated as each Recipe IR check finishes
    if j["status"] == "done":
        out["run"] = load_run(j["run_id"])
    return out


def load_run(run_id: str) -> dict:
    d = RUNS / run_id
    res = json.loads((d / "result.json").read_text())
    trace = [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines() if l.strip()]
    handoffs = {p.stem.removeprefix("handoff_"): json.loads(p.read_text()) for p in d.glob("handoff_*.json")}
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    exp = None
    sc = (res.get("scenario") or {}).get("snapshot")
    if sc and sc.get("target"):
        rec = next((r for r in res["recommendations"] if r["candidate_id"] == sc["target"]["id"]), None)
        exp = S.check_expectation(load_snapshot(d / "snapshot.json"), rec)
    return {"result": res, "trace": trace, "handoffs": handoffs, "meta": meta, "scenario_check": exp}


def do_recheck(body: dict) -> dict:
    parent_dir = RUNS / body["run_id"]
    parent = json.loads((parent_dir / "result.json").read_text())
    req = MealRequest.model_validate(parent["request"])
    snap = _snapshot(body, parent_dir)
    prof = _profile(body, snap)
    run_id = _rid("recheck")
    d = RUNS / run_id
    d.mkdir(parents=True)
    pmeta = json.loads((parent_dir / "meta.json").read_text()) if (parent_dir / "meta.json").exists() else {}
    (d / "snapshot.json").write_text(snap.model_dump_json(indent=1))
    (d / "profile.json").write_text(prof.model_dump_json(indent=1))
    (d / "meta.json").write_text(json.dumps({**pmeta, "recheck_of": body["run_id"]}))
    if (parent_dir / "cache").is_dir():                      # keep the source recording with the derived run
        import shutil
        shutil.copytree(parent_dir / "cache", d / "cache")
    recheck_candidates(parent, req, snap, prof, run_dir=d, run_id=run_id)
    return load_run(run_id)


def do_scenario(body: dict) -> dict:
    snap = _snapshot(body)
    prof = _profile(body, snap)
    act = body.get("action")
    if act == "assume":
        f = body.get("flags") or {}
        s2, p2 = S.assume(snap, prof, skills=bool(f.get("skills")), equipment=bool(f.get("equipment")),
                          quantities=bool(f.get("quantities")))
        desc = "; ".join(a for x in (s2.scenario, p2.scenario) if x for a in x.get("assumptions", [])) or "no assumption"
    elif act == "generate":
        run = json.loads((RUNS / body["run_id"] / "result.json").read_text())
        cand = RecipeCandidate.model_validate(run["candidates"][body["candidate_id"]])
        req = MealRequest.model_validate(run["request"])
        s2, p2, desc = S.generate(body["kind"], int(body.get("seed", 0)), snap, prof, cand, req)
    elif act == "random":
        s2, p2 = S.random_kitchen(int(body.get("seed", 0)), snap), prof
        desc = s2.scenario["assumptions"][-1]
    else:
        raise ValueError(f"unknown scenario action {act!r}")
    return {"snapshot": json.loads(s2.model_dump_json()), "profile": json.loads(p2.model_dump_json()),
            "description": desc}


def do_select(body: dict) -> dict:
    d = RUNS / body["run_id"]
    res = json.loads((d / "result.json").read_text())
    cid = body["candidate_id"]
    req = MealRequest.model_validate(res["request"])
    cand = RecipeCandidate.model_validate(res["candidates"][cid])
    orig = next((Recommendation.model_validate(r) for r in res["recommendations"] if r["candidate_id"] == cid), None)
    ir_note = None
    if cand.ir is None and (d / "cache" / "pages").is_dir() and not body.get("no_ir"):
        # a planning handoff needs Recipe IR (steps + dependencies): extract this one candidate now, from the cached
        # page (no refetch), budget-checked and recorded
        from . import model_budget
        from .agent import EST_IR_USD
        from .extract import build_candidate
        from .llm import Interpreter
        from .web import ReplayFetcher
        fr = ReplayFetcher(d / "cache").fetch(cand.url)
        if fr.body:
            model_budget.check(EST_IR_USD, f"Recipe IR extraction of '{cand.title[:40]}'")
            interp = Interpreter(IR_MODEL, record_dir=d / "cache" / "llm")
            t0 = time.time()
            c2 = build_candidate(cand.url, fr.body, content_type=fr.content_type, interpreter=interp, found_by=cand.found_by)
            tot = interp.meter.totals()
            model_budget.record("recipe_ir", tot.get("cost_usd"), model=IR_MODEL, candidate=cid, latency_s=round(time.time() - t0, 1))
            if c2.ir is not None:
                c2.found_via = cand.found_via
                cand = c2
                res["candidates"][cid] = json.loads(c2.model_dump_json())
                (d / "result.json").write_text(json.dumps(res, indent=1))
            ir_note = (f"Recipe IR at selection: {c2.ir_status}; " + ("reused from the shared cache, $0" if interp.last.get("cached")
                       else f"${tot.get('cost_usd') or 0:.4f}, {time.time() - t0:.0f} s") + f" ({IR_MODEL})")
    latest = _snapshot(body, d)                         # the inputs in force now (edited kitchen / scenario)
    prof = _profile(body, latest) if body.get("profile") else CapabilityProfile.model_validate(res["profile"])
    h = build_handoff(res["run_id"], cand, orig, req, latest, prof,
                      run_snapshot_ref=f"{res['snapshot']['id']}@v{res['snapshot']['version']}",
                      run_snapshot_fp=(res.get("inputs") or {}).get("snapshot"),
                      run_profile_fp=(res.get("inputs") or {}).get("profile"))
    (d / f"handoff_{cid}.json").write_text(h.model_dump_json(indent=1))
    tr = Tracer(res["run_id"])
    tr.path = d / "trace.jsonl"
    tr._n = sum(1 for _ in tr.path.open())
    v = h.validation
    e = tr.event("select", f"selected {cand.title}; recheck against {latest.ref()} / {prof.name}: {h.label} -> handoff "
                 f"{h.eligibility}" + (" (kitchen changed since the search)" if v["stale_snapshot"] else "")
                 + (" (profile changed since the search)" if v["profile_changed"] else "")
                 + (" [SIMULATED inputs]" if v["simulated_inputs"] else ""), candidate_id=cid,
                 constraint_ids=[c.id for c in req.hard()],
                 output={"eligibility": h.eligibility, "validation": v, "scenario": h.scenario})
    if ir_note:
        tr.event("model_call", ir_note, parent=e, candidate_id=cid)
    tr.event("export", f"planning handoff: {len(h.steps)} steps; dependencies from {h.dependency_source}"
             + ("" if cand.ir is not None else " (NO Recipe IR: source order only; capability compatibility is preliminary)"),
             parent=e, candidate_id=cid)
    return load_run(body["run_id"])


def do_save_case(body: dict) -> dict:
    d = RUNS / body["run_id"]
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    out = C.save_case(d, body.get("name") or "case", body.get("expected") or {}, meta)
    return {"case": out.name, "path": str(out.relative_to(ROOT)), "cases": C.list_cases()}


def _safe(rid: str) -> bool:
    return bool(rid) and "/" not in rid and ".." not in rid


# ------------------------------------------------------------------ the conversational agent (orchestrator.py)
AGENT_JOBS: dict[str, dict] = {}
SESSIONS: dict = {}
_SLOCK = threading.Lock()


def _session(sid: str | None, body: dict):
    from .orchestrator import Session
    with _SLOCK:
        if sid and sid in SESSIONS:
            return SESSIONS[sid]
        if sid:
            if not _safe(sid):
                raise ValueError("bad session id")
            s = Session.load(sid)
        else:
            s = Session.new(kitchen=body.get("kitchen") or "home_v1", profile=body.get("profile") or "home_cook")
        SESSIONS[s.s["id"]] = s
        return s


def _agent_job(fn) -> str:
    job = uuid.uuid4().hex[:10]
    AGENT_JOBS[job] = {"status": "running", "started": time.time(), "events": [], "result": None, "error": None}

    def work():
        try:
            AGENT_JOBS[job]["result"] = fn(lambda ev: AGENT_JOBS[job].__setitem__("events", ev))
            AGENT_JOBS[job]["status"] = "done"
        except Exception as e:
            AGENT_JOBS[job].update(status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    threading.Thread(target=work, daemon=True).start()
    return job


def agent_turn(body: dict) -> dict:
    s = _session(body.get("session_id"), body)
    msg = (body.get("message") or "").strip()
    if not msg:
        raise ValueError("empty message")
    if isinstance(body.get("context"), dict) and not s.s["history"]:
        s.set_context(body["context"])                # switches chosen before the first message
    return {"job": _agent_job(lambda prog: s.turn(msg, progress=prog)), "session_id": s.s["id"]}


def agent_context(body: dict) -> dict:
    """Change the switches. With a conversation under way this is an ACTION turn: the pool is rechecked under the
    new switches and the agent decides whether to re-present or search (the conversation is not reset)."""
    s = _session(body.get("session_id"), body)
    changes = s.set_context(body.get("context") or {})
    s.save()
    if not changes or not s.s["history"]:
        return {"session_id": s.s["id"], "context": s.ctx(), "changes": changes, "job": None}
    return {"session_id": s.s["id"], "context": s.ctx(), "changes": changes,
            "job": _agent_job(lambda prog: s.turn(None, progress=prog, action={"type": "context", "changes": changes}))}


def agent_recheck(body: dict) -> dict:
    """Explicit action: an older card rechecked with the current request, switches and setup. Recorded, and shown
    labelled as a recheck; the card's recorded result stays as it was."""
    t = body.get("turn")
    return agent_recipe(body["session_id"], body["candidate_id"], int(t) if t else None, recheck=True)


def _setup_view(s) -> dict:
    """The current setup for the three controls and the Edit sheet. Capability facts are read-only here."""
    from .capability import available_profiles, load_profile
    if s is None:                                    # no conversation yet: the default example, no session created
        from .orchestrator import DEFAULT_CONTEXT
        kit = json.loads((FIX / "kitchens" / "home_v1.json").read_text())
        cur = {"base": "home_v1", "note": "example setup 'home_v1' (unedited)", "kitchen": kit, "profile": "home_cook"}
        meta = {"session_id": None, "rev": None, "kitchen_ref": normalize_snapshot(kit).ref(),
                "context": dict(DEFAULT_CONTEXT), "revisions": []}
    else:
        cur = s.setup_at(s.setup_rev())
        meta = {"session_id": s.s["id"], "rev": s.setup_rev(), "kitchen_ref": s.snap.ref(), "context": s.ctx(),
                "revisions": [{k: x[k] for k in ("rev", "at", "base", "profile", "note", "diff", "after_turn")}
                              for x in s.s.get("setups", [])]}
    profs = []
    for n in available_profiles():
        p = load_profile(n)
        ops = {k: {"status": v.status, "note": v.note} for k, v in p.operations.items()}
        profs.append({"name": n, "environment": p.environment,
                      "kind": "human" if p.environment == "human" else "robot",
                      "label": {"human": "Human cook", "real_robot": "Robot (real hardware facts, read-only)",
                                "simulation": "Robot - SIMULATION profile (not real hardware)"}.get(p.environment, n),
                      "version": p.version, "evidence": p.evidence, "default_status": p.default_status,
                      "operations": ops})
    return {**meta, "base": cur.get("base"), "note": cur.get("note"), "kitchen": cur["kitchen"],
            "profile": cur.get("profile") or cur["kitchen"].get("capability_profile") or "home_cook", "profiles": profs,
            "examples": sorted(p.stem for p in (FIX / "kitchens").glob("*.json")),
            # suggestions for the equipment checklist: names the example setups already use (checker vocabulary)
            # suggestions for the equipment checklist: the checker's canonical names (rules/equipment.yaml) plus names
            # the example setups use
            "equipment_vocab": sorted(set(yaml.safe_load((HERE / "rules" / "equipment.yaml").read_text())["equipment"])
                                      | {str(e if isinstance(e, str) else e.get("name")).lower()
                                         for p in (FIX / "kitchens").glob("*.json")
                                         for e in json.loads(p.read_text()).get("equipment", [])})}


def agent_setup_get(sid: str | None) -> dict:
    return _setup_view(_session(sid, {}) if sid else None)


def agent_setup(body: dict) -> dict:
    """Save = a NEW setup revision, then (if a conversation is under way) an action turn that rechecks the shown
    recipes before the agent considers another search. Loading an example setup is also a saved revision."""
    s = _session(body.get("session_id"), {"kitchen": body.get("example") or body.get("base") or "home_v1",
                                           "profile": body.get("profile") or "home_cook"})
    if isinstance(body.get("context"), dict) and not s.s["history"]:
        s.set_context(body["context"])
    if body.get("example"):
        if not _safe(body["example"]) or not (FIX / "kitchens" / f"{body['example']}.json").exists():
            raise ValueError("unknown example setup")
        kit = json.loads((FIX / "kitchens" / f"{body['example']}.json").read_text())
        entry = s.save_setup(kit, body.get("profile") or kit.get("capability_profile") or "home_cook",
                             note=f"loaded example setup '{body['example']}'", base=body["example"])
    else:
        entry = s.save_setup(body["kitchen"], body["profile"], note=body.get("note") or "edited")
    job = None
    if s.s["history"]:
        job = _agent_job(lambda prog: s.turn(None, progress=prog,
                                             action={"type": "setup", "rev": entry["rev"], "diff": entry["diff"]}))
    return {**_setup_view(s), "job": job, "saved": {"rev": entry["rev"], "diff": entry["diff"]}}


def _turn_inputs(s, turn: int | None):
    """What a card from `turn` was checked against: that turn's recorded request (result.json `request`), switches
    and setup revision. Never today's request for an older card. -> (req, req_how, ctx, snap, setup_rev, result)"""
    from .contracts import MealRequest
    res = None
    if turn:
        f = s.dir / f"turn_{turn}" / "result.json"
        res = json.loads(f.read_text()) if f.exists() else None
    hist = next((h for h in s.s["history"] if h["turn"] == turn), None) if turn else None
    if not turn:
        return s.request(), "current request", s.ctx(), s.snap, s.setup_rev(), None
    ctx = (hist or {}).get("context") or (res or {}).get("context")
    rev = (hist or {}).get("setup_rev")
    snap = s.snap_at(rev)
    if res and res.get("request"):
        return MealRequest.model_validate(res["request"]), f"turn {turn}'s recorded request", ctx, snap, rev, res
    # not recorded: check with NO restrictions rather than today's, and say so
    return MealRequest(id="unrecorded", text=""), None, ctx, snap, rev, res


def agent_recipe(sid: str, cid: str, turn: int | None = None, recheck: bool = False) -> dict:
    """The swaps-and-details sheet, from the stored recipe and the binding checker, evaluated with the card's OWN
    turn inputs (request, switches, setup revision); no Recipe IR is run here. `recheck` is the explicit action
    "Recheck with my current setup": current request, switches and setup, recorded as its own trace group."""
    from .orchestrator import (evaluate_ctx, kitchen_items, nutrition_of, readiness, recipe_facts, constraint_status,
                               recipe_tags, asked_from_rows, eq_check_of, ingredient_rows, published_instructions, tag_defs)
    s = _session(sid, {})
    c = s.cand(cid)
    if c is None:
        raise ValueError("unknown recipe for this conversation")
    req, req_how, ctx, snap, rev, res = _turn_inputs(s, turn)
    ctx = ctx or s.ctx()
    if recheck:
        req, req_how, ctx, snap, rev = s.request(), "current request (recheck)", s.ctx(), s.snap, s.setup_rev()
    r = evaluate_ctx(c, req, snap, s.prof if recheck else s.prof_at(rev), ctx)
    card = next((x for x in (res or {}).get("cards", []) if x["id"] == cid), None)
    rows_then = (res or {}).get("looking_for")
    # requirement statuses: the card's recorded ones for an older card; recomputed only for current/recheck
    reqs = (card or {}).get("requirements") if (card and not recheck and card.get("requirements") is not None) \
        else s._req_status(cid, req)
    if recheck:
        card = None
    # tags: as recorded on the card; else computed now with the current tag rules, under that turn's switches, and
    # "asked for" ONLY from that turn's recorded request (never today's). No record -> the indicator is omitted.
    if (card or {}).get("tags"):
        tags, tags_how = card["tags"], {"recorded": True, "rules": card.get("tags_rules") or "before rule versioning",
                                        "asked_from": "recorded with the card"}
    elif req_how:
        tags = recipe_tags(s.corpus, c, req, constraint_status(r, req), snap, ctx, nutrition_of(s.corpus, c),
                           eq_check=eq_check_of(r, ctx))
        tags_how = {"recorded": False, "rules": tag_defs()["version"], "asked_from": req_how}
    else:
        asked = asked_from_rows(rows_then, (card or {}).get("constraint_status") or {}) if rows_then is not None else {}
        tags = recipe_tags(s.corpus, c, None, {}, snap, ctx, nutrition_of(s.corpus, c), asked=asked,
                           eq_check=eq_check_of(r, ctx))
        tags_how = {"recorded": False, "rules": tag_defs()["version"],
                    "asked_from": f"turn {turn}'s shown requirements" if rows_then is not None else None}
    if recheck:
        s.record_recheck(cid, turn, {"request": req_how, "context": ctx, "setup_rev": rev, "label": r.label,
                                     "dimensions": r.dimensions})
    items = kitchen_items(r)
    checks_done = [x for x in s.s.get("swap_checks", []) if x["id"] == cid]
    sel = [x for x in s.s.get("selections", []) if x["id"] == cid]
    return {"id": cid, "title": c.title, "url": c.url, "site": c.url.split("/")[2], "image": c.image,
            "context": ctx, "context_is_current": ctx == s.ctx(),
            "checked_with": {"request": req_how or "not recorded for that turn: no restrictions applied",
                             "setup_rev": rev, "current_setup_rev": s.setup_rev(), "recheck": recheck,
                             "turn": turn, "kitchen": snap.ref()},
            "facts": recipe_facts(s.corpus, c), "nutrition": nutrition_of(s.corpus, c),
            "tags": tags, "tags_recorded": tags_how["recorded"], "tags_how": tags_how,
            "checks_version": (card or {}).get("version"),
            "ingredient_rows": ingredient_rows(r, c, req, ctx, (card or {}).get("substitutions") or [],
                                               [x for x in s.s.get("swap_checks", []) if x["id"] == cid]),
            "instructions": published_instructions(s.corpus, c),
            "readiness": readiness(r, c, req, ctx, reqs, constraint_status(r, req)),
            "ingredients": [{"raw": i.raw, "optional": i.optional} for i in c.ingredients],
            "kitchen_items": items,
            "restriction_checks": [{"constraint": x.constraint_id, "verdict": x.verdict, "text": x.explanation,
                                    "subject": x.subject} for x in r.results if x.dimension in ("dietary", "request")],
            "restrictions": [{"id": k.id, "value": k.value.replace("_", "-"), "kind": k.kind, "force": k.force,
                              "status": constraint_status(r, req).get(k.id)} for k in req.constraints],
            "swaps": {"proposed": (card or {}).get("substitutions") or [],
                      "proposed_note": "proposed by the agent; not checked until you check it",
                      "recipe_alternatives": [{"line": x["line"], "uses": x["uses"]} for x in items if x["status"] == "alternative"],
                      "checked": checks_done},
            "equipment": [x.name for x in c.equipment], "steps": [st.text for st in c.steps],
            "plan": {"detailed_check": c.ir_status or "not run (runs when you prepare a cooking plan)",
                     "selections": [{"after_turn": x["after_turn"], "plan_kind": x["plan_kind"]} for x in sel]},
            "check_event": (card or {}).get("check_event"),
            "unavailable": {"nutrition_estimate": "no nutrition database: values come only from the recipe page",
                            "allergens": "only the restrictions you asked for are checked",
                            "difficulty": "no difficulty rating yet: the step count is shown instead",
                            "prices": "no price data", "portion": "values are per the page's stated serving"}}


def agent_client_error(body: dict) -> dict:
    """A UI failure: logged next to the session's traces (shown in /flow), never shown raw to the user."""
    from .orchestrator import STATE_ROOT
    sid = body.get("session_id") or "no_session"
    if not _safe(sid):
        raise ValueError("bad session id")
    d = STATE_ROOT / sid
    d.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "where": str(body.get("where"))[:120],
           "error": str(body.get("error"))[:600], "card": body.get("card")}
    with (d / "ui_errors.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"logged": True}


def agent_swap(body: dict) -> dict:
    s = _session(body["session_id"], body)
    return s.check_swap(body["candidate_id"], body["for"], body["use"], after_turn=body.get("turn"))


SECRET = re.compile(r"(api[_-]?key|token|authorization|secret|password)", re.I)


def _redact(x, depth=0):
    """Graph inputs/outputs: drop secret-looking keys, cut long text (page bodies stay on disk, not in the view)."""
    if isinstance(x, dict):
        return {k: ("[redacted]" if SECRET.search(str(k)) else _redact(v, depth + 1)) for k, v in list(x.items())[:60]}
    if isinstance(x, list):
        return [_redact(v, depth + 1) for v in x[:40]] + ([f"... {len(x) - 40} more"] if len(x) > 40 else [])
    if isinstance(x, str) and len(x) > 1500:
        return x[:1500] + f"... [{len(x) - 1500} more characters]"
    return x


def campaign_status() -> dict:
    """Everything /evals shows before any run: case definitions, Jack's review state, the manifest that a run would
    freeze, the spend estimate, and the scored runs (none until Jack's review is done)."""
    from . import campaign as CA
    rv = CA.reviews()
    cases = [{**{k: v for k, v in c.items() if not k.startswith("_")}, "set": c["_set"], "sha": CA.case_sha(
        {k: v for k, v in c.items() if not k.startswith("_")}), "review": CA.review_state(c, rv),
        "review_history": [r for r in CA._jsonl(CA.REVIEWS) if r["case_id"] == c["id"]],
        "baseline_compatible": CA.baseline_compatible(c)} for c in CA.all_cases()]
    return {"cases": cases, "validate": CA.validate(), "manifest": CA.manifest(),
            "estimate": CA.estimate("fresh", ["agent", "baseline"], 1), "runs": CA.list_runs(),
            "checks": {k: v["measure"] for k, v in CA.CHECKS.items()}, "critical": sorted(CA.CRITICAL),
            "usefulness": CA._jsonl(CA.USEFULNESS)}


def campaign_run(name: str) -> dict:
    from . import campaign as CA
    d = CA.RUNS / name
    if not (d / "scores.json").exists():
        raise ValueError("no such scored run")
    recs = CA._jsonl(d / "records.jsonl")
    brief = []
    for r in recs:
        steps = []
        for st in r.get("steps", []):
            res = st.get("result") or {}
            steps.append({"step": st["step"], "kind": st["kind"], "input": st.get("input"), "error": st.get("error"),
                          "type": res.get("type"), "message": res.get("message"), "turn": res.get("turn"),
                          "selection": {k: (res.get("selection") or {}).get(k) for k in ("plan_kind", "eligibility", "title")}
                          if res.get("selection") else None,
                          "cards": [{"id": c["id"], "title": c["title"], "image": c.get("image"), "url": c.get("url"),
                                     "badge": (c.get("readiness") or {}).get("badge"),
                                     "tags": [t["code"] + ("?" if t.get("state") != "confirmed" else "") for t in c.get("tags") or [] if t.get("show")]}
                                    for c in res.get("cards", [])],
                          "baseline": [{"title": x.get("title"), "status": x.get("label") or x.get("status")}
                                       for x in ((st.get("baseline") or {}).get("recommendations") or [])],
                          "wall_s": st.get("wall_s"), "trace": st.get("trace")})
        brief.append({"case_id": r.get("case_id"), "arm": r.get("arm"), "rep": r.get("rep"), "session_id": r.get("session_id"),
                      "error": r.get("error"), "steps": steps})
    return {**json.loads((d / "scores.json").read_text()), "records": brief,
            "spend": json.loads((d / "spend.json").read_text()) if (d / "spend.json").exists() else None}


def agent_sessions() -> list[dict]:
    from .orchestrator import STATE_ROOT
    out = []
    for d in sorted(STATE_ROOT.glob("*/state.json"), reverse=True)[:40]:
        try:
            st = json.loads(d.read_text())
        except Exception:
            continue
        if st.get("history") and not st["id"].startswith("eval_"):     # evaluation sessions: listed on /evals
            out.append({"id": st["id"], "first": (st["turns"] or [""])[0][:80], "turns": len(st["history"])})
    return out


def rule_files() -> list[dict]:
    """Each rule file's version and review status, read from its own header (never restated here). A file whose
    header states no status is reported as 'no review status recorded'."""
    out = []
    for f in sorted((Path(__file__).parent / "rules").glob("*.yaml")):
        head = f.read_text().splitlines()[:15]
        ver = next((l.split(":", 1)[1].strip() for l in head if l.startswith("version:")), None)
        st = next((re.search(r"Status:\s*([^.]*)", l).group(1).strip() for l in head if re.search(r"Status:", l)), None)
        rev = next((l.lstrip("# ").strip() for l in head if "Reviewer:" in l), None)
        out.append({"file": f.name, "version": ver, "status": st or "no review status recorded", "reviewer": rev,
                    "draft": bool(st and "DRAFT" in st.upper())})
    return out


def agent_flow(sid: str) -> dict:
    """Every recorded event of a conversation, grouped by turn (and selection), for the run map. Nothing inferred:
    edges come from each event's recorded cause/children."""
    from .orchestrator import STATE_ROOT
    d = STATE_ROOT / sid
    if not _safe(sid) or not (d / "state.json").exists():
        return {"groups": []}
    st = json.loads((d / "state.json").read_text())
    groups = []

    corr: dict = {}                     # explicit correction records; trace files keep the original values
    cf = d / "corrections.jsonl"
    if cf.exists():
        for l in cf.read_text().splitlines():
            if l.strip():
                c = json.loads(l)
                corr.setdefault((c["file"], c["event_id"]), []).append(c)

    def read(p):
        rel = str(p.relative_to(d))
        out = []
        for l in (p.read_text().splitlines() if p.exists() else []):
            if not l.strip():
                continue
            e = _redact(json.loads(l))
            for c in corr.get((rel, e["event_id"]), []):
                e.setdefault("corrections", []).append({k: c.get(k) for k in ("field", "type", "original", "corrected",
                                                                               "reason", "note", "at", "by")})
                if c.get("type") != "annotation":
                    f = c["field"]
                    if f.startswith("output."):
                        e.setdefault("output", {})[f.split(".", 1)[1]] = c["corrected"]
                    else:
                        e[f] = c["corrected"]
            out.append(e)
        return out
    for h in st["history"]:
        groups.append({"kind": "turn", "turn": h["turn"], "label": h["message"], "context": h.get("context"),
                       "events": read(d / f"turn_{h['turn']}" / "trace.jsonl")})
    for sel in st.get("selections", []):
        groups.append({"kind": "select", "turn": sel["after_turn"], "label": f"select {sel['id']} ({sel['plan_kind']})",
                       "context": sel.get("context"), "events": read(d / sel["trace"] / "trace.jsonl")})
    for sw in st.get("swap_checks", []):
        groups.append({"kind": "swap", "turn": sw["after_turn"] or 0, "label": f"swap check: {sw['for'][:40]} -> {sw['use'][:40]}",
                       "trace": sw["trace"], "events": read(d / sw["trace"] / "trace.jsonl")})
    for rc in st.get("rechecks", []):
        groups.append({"kind": "recheck", "turn": rc.get("after_turn") or 0,
                       "label": f"recheck {rc['id']} (card from turn {rc['card_turn']}) with setup rev {rc.get('setup_rev')}",
                       "trace": rc["trace"], "events": read(d / rc["trace"] / "trace.jsonl")})
    for su in st.get("setups", []):
        groups.append({"kind": "setup", "turn": su.get("after_turn") or 0, "label": f"setup revision {su['rev']}: {su.get('note') or ''}",
                       "trace": su["trace"], "events": read(d / su["trace"] / "trace.jsonl")})
    after = {x["id"]: x["after_turn"] for x in st.get("selections", [])}
    for p in sorted(d.glob("robocasa_*/trace.jsonl")):      # map, review + start, end: linked to the viewer's run id
        cid = p.parent.name.removeprefix("robocasa_")
        groups.append({"kind": "robocasa", "turn": after.get(cid) or 0, "label": f"RoboCasa run of {cid}", "cid": cid,
                       "trace": p.parent.name, "events": read(p)})
    groups.sort(key=lambda g: (g["turn"], {"turn": 0, "swap": 1, "recheck": 2, "select": 3, "setup": 4, "robocasa": 5}[g["kind"]]))
    ue = d / "ui_errors.jsonl"
    ui_errors = [json.loads(l) for l in ue.read_text().splitlines() if l.strip()] if ue.exists() else []
    has_corr = (d / "corrections.jsonl").exists()
    return {"id": sid, "groups": groups, "context_log": st.get("context_log", []), "context": st.get("context"),
            "setup_current": st.get("setup_current"), "setups": [{k: x.get(k) for k in ("rev", "at", "base", "profile", "note", "diff")}
                                                                 for x in st.get("setups", [])],
            "ui_errors": ui_errors[-50:], "corrections_file": "corrections.jsonl" if has_corr else None,
            "rule_files": rule_files()}


def agent_select(body: dict) -> dict:
    s = _session(body["session_id"], body)
    return {"job": _agent_job(lambda prog: s.select(body["candidate_id"])), "session_id": s.s["id"]}


def agent_job(job: str) -> dict:
    j = AGENT_JOBS.get(job)
    if j is None:
        return {"status": "unknown"}
    return {"status": j["status"], "elapsed_s": round(time.time() - j["started"], 1), "events": j["events"],
            "result": j["result"], "error": j["error"]}


def agent_session(sid: str) -> dict:
    """A saved conversation (turns + their results), so /chat#<sid> can redraw it after a reload."""
    from .orchestrator import STATE_ROOT
    d = STATE_ROOT / sid
    if not _safe(sid) or not (d / "state.json").exists():
        return {"turns": []}
    st = json.loads((d / "state.json").read_text())
    out = []
    hist = st.get("history") or [{"turn": i, "message": m} for i, m in enumerate(st["turns"], 1)]
    for h in hist:
        f = d / f"turn_{h['turn']}" / "result.json"
        out.append({"turn": h["turn"], "message": h["message"], "action": h.get("action"),
                    "result": json.loads(f.read_text()) if f.exists() else None})
    sels = []
    for sel in st.get("selections", []):
        f = d / f"selection_{sel['id']}.json"
        sels.append({**sel, "result": json.loads(f.read_text()) if f.exists() else None})
    return {"id": sid, "kitchen": st["kitchen"], "profile": st["profile"], "turns": out,
            "context": st.get("context") or {"inventory": True, "equipment": True, "robot": True},
            "context_log": st.get("context_log", []), "selections": sels,
            "setup_current": st.get("setup_current"), "rechecks": st.get("rechecks", [])}


def agent_trace(sid: str, turn: int) -> list[dict]:
    from .orchestrator import STATE_ROOT
    p = STATE_ROOT / sid / f"turn_{turn}" / "trace.jsonl"
    if not _safe(sid) or not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        e = json.loads(l)
        out.append({k: e.get(k) for k in ("stage", "ts", "summary", "latency_ms", "cost_usd", "input", "output")})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            if self.path.split("?")[0] in ("/", "/index.html"):
                return self._send(200, (HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path.split("?")[0] in ("/app", "/app.html"):
                return self._send(200, (HERE / "static" / "app.html").read_bytes(), "text/html; charset=utf-8")
            if self.path.split("?")[0] in ("/flow", "/flow.html"):
                return self._send(200, (HERE / "static" / "flow.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/agent/sessions":
                return self._send(200, agent_sessions())
            if self.path.startswith("/api/agent/flow/"):
                return self._send(200, agent_flow(self.path.rsplit("/", 1)[-1]))
            if self.path.startswith("/api/agent/recipe/"):
                path, _, qs = self.path.partition("?")
                _, _, _, _, sid, cid = path.split("/")[:6]
                if not _safe(sid) or not _safe(cid):
                    return self._send(400, {"error": "bad id"})
                t = re.search(r"(?:^|&)turn=(\d+)", qs)
                return self._send(200, agent_recipe(sid, cid, int(t.group(1)) if t else None))
            if self.path.split("?")[0] in ("/chat", "/chat.html"):
                return self._send(200, (HERE / "static" / "chat.html").read_bytes(), "text/html; charset=utf-8")
            if self.path.split("?")[0] == "/api/agent/setup" or self.path.startswith("/api/agent/setup/"):
                sid = self.path.split("?")[0].removeprefix("/api/agent/setup").strip("/") or None
                if sid and not _safe(sid):
                    return self._send(400, {"error": "bad id"})
                return self._send(200, agent_setup_get(sid))
            if self.path.startswith("/api/agent/job/"):
                return self._send(200, agent_job(self.path.rsplit("/", 1)[-1]))
            if self.path.startswith("/api/agent/session/"):
                return self._send(200, agent_session(self.path.rsplit("/", 1)[-1]))
            if self.path.startswith("/api/agent/trace/"):
                _, _, _, _, sid, turn = self.path.split("/")[:6]
                return self._send(200, agent_trace(sid, int(turn)))
            if self.path.split("?")[0] in ("/evals", "/evals.html"):
                return self._send(200, (HERE / "static" / "evals.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/campaign/status":
                return self._send(200, campaign_status())
            if self.path.startswith("/api/campaign/run/"):
                name = self.path.rsplit("/", 1)[-1]
                if not _safe(name):
                    return self._send(400, {"error": "bad run"})
                return self._send(200, campaign_run(name))
            if self.path in ("/review", "/review.html"):
                return self._send(200, (HERE / "static" / "review.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/parser_cases":
                from . import parser_eval as PE
                reviews = PE.load_reviews()
                return self._send(200, {"cases": [{**c, "review": PE.review_status(c, reviews)} for c in PE.load_cases()],
                                        "frozen": PE.FREEZE.exists()})
            if self.path == "/api/model_status":
                from . import model_budget
                from .parsing import parser_choice
                return self._send(200, {**model_budget.status(), "parser": parser_choice(), "ir_model": IR_MODEL})
            if self.path == "/api/search_status":
                prov = live_search_provider()
                import os
                return self._send(200, {"provider": prov, "label": LIVE_LABEL[prov],
                                        "selected_by": "RECIPE_SEARCH_PROVIDER" if os.environ.get("RECIPE_SEARCH_PROVIDER")
                                        else "default (brave)",
                                        "quota": serpapi_account() if prov == "serpapi" else None})
            if self.path == "/api/robocasa/status":
                from . import robocasa_bridge as RB
                return self._send(200, RB.status())
            if self.path == "/api/robocasa/demo":
                from . import robocasa_bridge as RB
                return self._send(200, RB.verified_demo() or {"error": "no verified demo recorded"})
            if self.path.startswith("/api/robocasa/pipeline/"):
                from . import robocasa_bridge as RB
                _, _, _, _, sid, cid = self.path.split("?")[0].split("/")[:6]
                if not _safe(sid) or not _safe(cid):
                    return self._send(400, {"error": "bad id"})
                return self._send(200, RB.pipeline(sid, cid))
            if self.path.startswith("/api/robocasa/run/"):
                from . import robocasa_bridge as RB
                _, _, _, _, sid, cid = self.path.split("?")[0].split("/")[:6]
                if not _safe(sid) or not _safe(cid):
                    return self._send(400, {"error": "bad id"})
                return self._send(200, RB.run_status(sid, cid))
            if self.path == "/api/presets":
                return self._send(200, presets())
            if self.path == "/api/runs":
                runs = sorted((p.name for p in RUNS.glob("*") if (p / "result.json").exists()), reverse=True) if RUNS.exists() else []
                return self._send(200, runs[:80])
            if self.path == "/api/cases":
                return self._send(200, C.list_cases())
            if self.path.startswith("/api/job/"):
                return self._send(200, job_status(self.path.rsplit("/", 1)[-1]))
            if self.path.startswith("/api/run/"):
                rid = self.path.rsplit("/", 1)[-1]
                if not _safe(rid) or not (RUNS / rid / "result.json").exists():
                    return self._send(404, {"error": "no such run"})
                return self._send(200, load_run(rid))
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 2_000_000:
                return self._send(413, {"error": "request too large"})
            body = json.loads(self.rfile.read(n) or b"{}")
            if "run_id" in body and not _safe(body["run_id"]):
                return self._send(400, {"error": "bad run id"})
            if self.path == "/api/campaign/review":       # only /evals calls this, on Jack's click
                from . import campaign as CA
                return self._send(200, CA.record_review(body["id"], body["verdict"], body.get("note", ""), "jack"))
            if self.path == "/api/campaign/usefulness":   # only /evals calls this, on Jack's click
                from . import campaign as CA
                return self._send(200, CA.record_usefulness(body["run"], body["id"], body["arm"], int(body["rep"]),
                                                            int(body["score"]), body.get("note", ""), "jack"))
            if self.path == "/api/parser_review":         # only the review page calls this, on Jack's click
                from . import parser_eval as PE
                PE.record_review(body["id"], body["verdict"], body.get("note", ""), "jack")
                return self._send(200, {"ok": True})
            routes = {"/api/run": start_run, "/api/recheck": do_recheck, "/api/scenario": do_scenario,
                      "/api/select": do_select, "/api/save_case": do_save_case,
                      "/api/agent/turn": agent_turn, "/api/agent/select": agent_select,
                      "/api/agent/context": agent_context, "/api/agent/swap": agent_swap,
                      "/api/agent/recheck": agent_recheck, "/api/agent/setup": agent_setup,
                      "/api/agent/client_error": agent_client_error}
            if self.path == "/api/robocasa/demo":          # the verified demo shortcut: revalidate + map, no search
                from . import robocasa_bridge as RB
                sid = body.get("session_id") or None
                if sid and not _safe(sid):
                    return self._send(400, {"error": "bad id"})
                s = _session(sid, {"kitchen": RB.PROFILE_NAME, "profile": RB.PROFILE_NAME})
                return self._send(200, RB.demo_select(s))
            if self.path in ("/api/robocasa/prepare", "/api/robocasa/cancel"):
                from . import robocasa_bridge as RB
                sid, cid = str(body.get("session_id") or ""), str(body.get("candidate_id") or "")
                if not _safe(sid) or not _safe(cid):
                    return self._send(400, {"error": "bad id"})
                if self.path == "/api/robocasa/cancel":
                    return self._send(200, RB.cancel_prepare(sid, cid))
                return self._send(200, RB.prepare(_session(sid, {}), cid, force=body.get("force") is True))
            if self.path in ("/api/robocasa/map", "/api/robocasa/run", "/api/robocasa/stop"):
                from . import robocasa_bridge as RB
                sid, cid = str(body.get("session_id") or ""), str(body.get("candidate_id") or "")
                if not _safe(sid) or not _safe(cid):
                    return self._send(400, {"error": "bad id"})
                if self.path == "/api/robocasa/map":
                    return self._send(200, RB.map_selection(sid, cid))
                if self.path == "/api/robocasa/stop":
                    return self._send(200, RB.stop(sid, cid))
                return self._send(200, RB.run(sid, cid, body.get("accept_adaptations") is True, body.get("max_cost"),
                                              body.get("fingerprint"), body.get("setup_rev", RB.UNSET)))
            if self.path in routes:
                return self._send(200, routes[self.path](body))
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})


def serve(host: str = "127.0.0.1", port: int = 8765):
    load_env()
    RUNS.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"recipe agent UI on http://{host}:{port}  (runs saved in {RUNS}; keys present: "
          f"{[k for k, v in key_status().items() if v]})")
    httpd.serve_forever()
