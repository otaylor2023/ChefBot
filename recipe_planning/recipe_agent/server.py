"""Local web UI backend (stdlib only): python -m recipe_agent serve  ->  http://127.0.0.1:8765

GET  /                       the page (static/index.html)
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
from .web import make_providers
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


def presets() -> dict:
    kitchens = {p.stem: json.loads(p.read_text()) for p in sorted((FIX / "kitchens").glob("*.json"))}
    keys = key_status()
    from recipe_ir.config import DEFAULT_RECIPE_MODEL
    llm = ([LLM_DEFAULT] if keys["OPENROUTER_API_KEY"] else []) + ([DEFAULT_RECIPE_MODEL] if keys["OPENAI_API_KEY"] else [])
    urls = [u.strip() for u in URLS_FILE.read_text().splitlines()] if URLS_FILE.exists() else []
    modes = [{"id": "fixture", "label": "Fixture web (offline, synthetic .test pages)"},
             {"id": "urls", "label": "Supplied-URL mode (your URL list; no web search)"},
             {"id": "live", "label": "Web search: " + ("Brave API" if keys["BRAVE_API_KEY"] else
                                                       "DuckDuckGo keyless (currently blocked: HTTP 202)")}]
    return {"kitchens": kitchens, "profiles": available_profiles(), "examples": EXAMPLES, "modes": modes, "llm": llm,
            "keys": keys, "urls": [u for u in urls if u and not u.startswith("#")], "scenario_kinds": S.KINDS}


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


def start_run(body: dict) -> dict:
    req = parse_request(body["request"])
    for f in body.get("followups") or []:
        if f and f.strip():
            req = update_request(req, f)
    if body.get("answers"):
        req = apply_structured(req, body["answers"])
    snap = _snapshot(body)
    prof = _profile(body, snap)
    mode = body.get("mode", "fixture")
    run_id = _rid(f"{mode}_{body.get('strategy', 'loop')}")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if mode == "urls":
        urls = [u.strip() for u in (body.get("urls") or []) if u.strip() and not u.strip().startswith("#")]
        if not urls:
            raise ValueError("supplied-URL mode needs at least one URL")
        search, fetcher = make_providers("live", FIX / "web", cache_dir=run_dir / "cache", urls=urls)
    elif mode == "live":
        search, fetcher = make_providers("live", FIX / "web", cache_dir=run_dir / "cache")
    else:
        search, fetcher = make_providers("fixture", FIX / "web", cache_dir=run_dir / "cache")
    interp = None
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
                                                   "llm": body.get("llm"), "replay": False}))
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "running", "run_id": run_id, "started": time.time(), "error": None, "llm": body.get("llm")}

    def work():
        try:
            run_agent(req, snap, prof, search, fetcher, strategy=body.get("strategy", "loop"), budget=budget,
                      interpreter=interp, run_dir=run_dir, run_id=run_id)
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
    tr.event("export", f"planning handoff: {len(h.steps)} steps; dependencies from {h.dependency_source}", parent=e,
             candidate_id=cid)
    return load_run(body["run_id"])


def do_save_case(body: dict) -> dict:
    d = RUNS / body["run_id"]
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    out = C.save_case(d, body.get("name") or "case", body.get("expected") or {}, meta)
    return {"case": out.name, "path": str(out.relative_to(ROOT)), "cases": C.list_cases()}


def _safe(rid: str) -> bool:
    return bool(rid) and "/" not in rid and ".." not in rid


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
            if self.path in ("/", "/index.html"):
                return self._send(200, (HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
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
            routes = {"/api/run": start_run, "/api/recheck": do_recheck, "/api/scenario": do_scenario,
                      "/api/select": do_select, "/api/save_case": do_save_case}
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
