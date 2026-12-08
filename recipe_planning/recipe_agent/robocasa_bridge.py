"""The recipe agent -> ChefBot's RoboCasa executor: the selected recipe's validated handoff becomes a RoboCasa job
(recipe_ir.to_robocasa), the user reviews its adaptations, and an explicit Start starts it through ChefBot's run
viewer (chefbot/scripts/run_live.py /api/start). No new search: the job is built from the handoff file of the
selection.

Exactly what was reviewed runs:
- the adapted variant has a fingerprint (sha256 of the job minus who made it); the job file is frozen under a name
  that ends in that fingerprint, so a later mapping can't overwrite what a run reads;
- Start carries the fingerprint and setup revision the user reviewed; it is refused if either has changed since,
  if this recipe already has a run going, or if the viewer is running any cook (one simulator at a time);
- after the run, the job.yaml the run folder kept is fingerprinted again and compared.

Spend: a run's LLM cap is checked against the shared ledger (model_budget, RECIPE_MODEL_BUDGET_USD) before it
starts, and its actual cost (end.json totals.cost_usd) is recorded there once it ends; a run stopped before its
end.json is recorded with the cost of the calls its trace shows.

Files, per conversation (runs/agent/<sid>/): robocasa_<cid>.json (the conversion), robocasa_runs.json (runs started),
robocasa_<cid>/trace.jsonl (map, review, start, end: linked to the viewer's run id; shown in /flow).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import model_budget
from .capability import cue_operations
from .orchestrator import STATE_ROOT

CHEFBOT = Path(os.environ.get("CHEFBOT_REPO") or Path(__file__).resolve().parents[2])
VIEWER = os.environ.get("CHEFBOT_VIEWER", "http://127.0.0.1:8791")
VIEWER_PORT = int(VIEWER.rsplit(":", 1)[-1].split("/")[0]) if VIEWER.count(":") >= 2 else 8791
PROFILE_NAME = "chefbot_robocasa"
DEFAULT_MAX_COST = 2.0
DEMO_FILE = Path(__file__).resolve().parents[1] / "sim_integration" / "verified_demo.json"
_RUN_LOCK = threading.Lock()
UNSET = object()


def _viewer(path: str, body: dict | None = None, timeout: float = 10) -> dict:
    req = urllib.request.Request(VIEWER + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def fingerprint(job: dict) -> str:
    """The adapted variant: everything the robot is told and checked against, not who made it or the file name."""
    j = {k: v for k, v in job.items() if k != "name"}
    j["source"] = {k: v for k, v in (job.get("source") or {}).items() if k not in ("session", "candidate_id", "from")}
    return hashlib.sha256(json.dumps(j, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def status() -> dict:
    try:
        kitchen = _viewer("/api/kitchen")
    except Exception as e:
        kitchen = {"ready": False, "text": "ChefBot run viewer not reachable", "detail": f"{type(e).__name__}: {e}"}
    return {"viewer_port": VIEWER_PORT, "kitchen": kitchen, "budget": model_budget.status(), "chefbot": str(CHEFBOT)}


def _sdir(sid: str) -> Path:
    d = STATE_ROOT / sid
    if not (d / "state.json").exists():
        raise ValueError("unknown conversation")
    return d


def _state(d: Path) -> dict:
    return json.loads((d / "state.json").read_text())


def _trace(d: Path, cid: str, stage: str, summary: str, *, output=None, error: str | None = None, kind: str = "code",
           fn: str = "robocasa_bridge", cost: float | None = None) -> str:
    """One event in this recipe's RoboCasa trace (robocasa_<cid>/trace.jsonl), appended; /flow shows it."""
    from .contracts import TraceEvent
    p = d / f"robocasa_{cid}" / "trace.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    n = sum(1 for l in p.read_text().splitlines() if l.strip()) + 1 if p.exists() else 1
    ev = TraceEvent(run_id=f"{d.name}_robocasa_{cid}", event_id=f"e{n:04d}", parent_id=f"e{n - 1:04d}" if n > 1 else None,
                    stage=stage, ts=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), summary=summary,
                    candidate_id=cid, output=output, error=error, cost_usd=cost, meta={"kind": kind, "fn": fn})
    with p.open("a") as f:
        f.write(ev.model_dump_json() + "\n")
    return ev.event_id


# ---------------------------------------------------------------- map: the validated plan -> a frozen RoboCasa job
def map_selection(sid: str, cid: str) -> dict:
    from recipe_ir.to_robocasa import convert, job_yaml
    d = _sdir(sid)
    hf = d / f"handoff_{cid}.json"
    if not hf.exists():
        if (d / f"plan_{cid}.json").exists():
            raise ValueError("this plan is exploratory (a limitation switch is off): turn the switches on and choose "
                             "the recipe again to validate it before mapping it to RoboCasa")
        raise ValueError("choose this recipe first: there is no validated plan for it")
    h = json.loads(hf.read_text())
    prof = str(h.get("profile") or "").split()[0]
    if prof != PROFILE_NAME:
        raise ValueError(f"this plan was validated for the cook '{prof}', not RoboCasa: switch the setup to the "
                         "RoboCasa kitchen and choose the recipe again")
    st = _state(d)
    sel = json.loads((d / f"selection_{cid}.json").read_text()) if (d / f"selection_{cid}.json").exists() else {}
    conv = convert(h, ops_of=cue_operations)
    # a hard requirement from the user's request that the selection could not confirm is never mapped away
    for r in sel.get("unresolved_requirements") or []:
        conv["adapted"]["blockers"].append({"kind": "request", "subject": r, "why": "a hard requirement from your "
                                            "request is not confirmed for this recipe", "change_needed": "drop or confirm it"})
    if conv["adapted"]["blockers"]:
        conv["adapted"]["compatible"], conv["job"], conv["job_name"] = False, None, None
    conv["handoff_file"] = hf.name
    conv["mapped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    conv["setup_rev"] = st.get("setup_current")
    conv["selection"] = {k: sel.get(k) for k in ("eligibility", "plan_note", "blockers", "unresolved_requirements",
                                                 "requirements", "label", "recipe_ir")}
    if conv["job"]:
        fp = fingerprint(conv["job"])
        conv["fingerprint"] = fp
        conv["job_name"] = f"{conv['job_name']}_{fp[:8]}"
        conv["job"]["name"] = conv["job_name"]
        jf = CHEFBOT / "chefbot" / "jobs" / f"{conv['job_name']}.yaml"
        if not jf.exists():                                   # same name = same variant: the frozen file is kept
            jf.write_text(job_yaml(conv))
        conv["job_file"] = str(jf)
    demo = verified_demo()
    conv["verified"] = ({"run": demo["run"], "matches": conv.get("fingerprint") == demo["fingerprint"]}
                        if demo and demo["recipe"]["url"] == conv["recipe"]["url"] else None)
    (d / f"robocasa_{cid}.json").write_text(json.dumps(conv, indent=1, ensure_ascii=False))
    a = conv["adapted"]
    _trace(d, cid, "robocasa_map",
           f"mapped to RoboCasa: as published {'runs' if conv['original']['compatible'] else 'does not run'}; adapted "
           + (f"runs with {len(a['adaptations'])} labelled change(s), job {conv['job_name']}" if a["compatible"]
              else f"blocked ({len(a['blockers'])} blocker(s))"),
           output={"job": conv["job_name"], "fingerprint": conv.get("fingerprint"), "setup_rev": conv["setup_rev"],
                   "adaptations": len(a["adaptations"]), "blockers": [b["why"] for b in a["blockers"]],
                   "matches_verified": (conv["verified"] or {}).get("matches")},
           fn="recipe_ir.to_robocasa.convert")
    return conv


# ---------------------------------------------------------------- the verified demo recipe (a shortcut, revalidated)
def verified_demo() -> dict | None:
    return json.loads(DEMO_FILE.read_text()) if DEMO_FILE.exists() else None


def demo_select(s) -> dict:
    """The shortcut: put the verified recipe into this conversation from the local catalog (no search), reuse its
    stored Recipe IR, then select it (revalidated against THIS conversation's current setup) and map it. The
    earlier success is evidence about the variant it ran, not a promise: the result says whether today's mapping is
    that same variant."""
    demo = verified_demo()
    if not demo:
        raise ValueError("no verified demo recipe is recorded on this machine (sim_integration/verified_demo.json)")
    if s.prof.name != PROFILE_NAME:
        raise ValueError("the verified demo needs the RoboCasa setup: set Who's cooking and the kitchen to "
                         "chefbot_robocasa first")
    url, cid = demo["recipe"]["url"], demo["recipe"]["candidate_id"]
    c = s.corpus.candidate(url)
    if c is None:
        raise ValueError(f"the verified recipe is not in this machine's catalog: {url}")
    if c.id != cid:
        raise ValueError(f"the catalog's copy of the verified recipe has a different id ({c.id}, verified {cid})")
    if c.content_hash != demo["recipe"]["content_hash"]:
        raise ValueError("the catalog's copy of the verified recipe has changed since it was verified")
    s._remember(c)
    if cid not in s.s["ir"]:                       # the stored interpretation, not a new model call
        src = STATE_ROOT / demo["source_session"] / "state.json"
        ir = json.loads(src.read_text())["ir"].get(cid) if src.exists() else None
        if ir:
            s.s["ir"][cid] = ir
    if not s.s["turns"] and s.req is None:          # no chat yet: no request restrictions, recorded as such
        from .contracts import MealRequest
        from .orchestrator import _h
        req = MealRequest(id="demo", text="", assumptions=["no request typed: opened from the verified demo shortcut"])
        s.s["parses"] = {_h(s.s["turns"]): {"req": json.loads(req.model_dump_json()),
                                            "info": {"parser": "none (no message: verified demo shortcut)"}}}
    s.save()
    out = s.select(cid)
    conv = map_selection(s.s["id"], cid) if out.get("plan_kind") == "validated" else None
    return {"session_id": s.s["id"], "candidate_id": cid, "selection": out, "mapped": bool(conv)}


# ---------------------------------------------------------------- run: explicit, exactly the reviewed variant
def _runs(d: Path) -> list[dict]:
    f = d / "robocasa_runs.json"
    return json.loads(f.read_text()) if f.exists() else []


def _save_runs(d: Path, runs: list[dict]) -> None:
    (d / "robocasa_runs.json").write_text(json.dumps(runs, indent=1))


def run(sid: str, cid: str, accept: bool, max_cost: float | None = None, fingerprint_reviewed: str | None = None,
        setup_rev_reviewed=UNSET) -> dict:
    with _RUN_LOCK:                                   # two clicks, two tabs: one launch
        d = _sdir(sid)
        cf = d / f"robocasa_{cid}.json"
        if not cf.exists():
            raise ValueError("map the recipe to RoboCasa first")
        conv = json.loads(cf.read_text())
        if not conv["adapted"]["compatible"] or not conv.get("job_name"):
            raise ValueError("not executable in RoboCasa: " + "; ".join(b["why"] for b in conv["adapted"]["blockers"]))
        if conv["adapted"]["adaptations"] and not accept:
            raise ValueError("review the adaptations and confirm them before running the adapted variant")
        if fingerprint_reviewed is not None and fingerprint_reviewed != conv.get("fingerprint"):
            raise ValueError("the variant changed after you reviewed it: review the current changes, then start again")
        cur_rev = _state(d).get("setup_current")
        if setup_rev_reviewed is not UNSET and setup_rev_reviewed != conv.get("setup_rev"):
            raise ValueError("you reviewed it against another setup revision: map it again and review it")
        if cur_rev != conv.get("setup_rev"):
            raise ValueError(f"the setup changed since this was mapped (revision {conv.get('setup_rev')} -> {cur_rev}): "
                             "choose the recipe again to revalidate it")
        jf = CHEFBOT / "chefbot" / "jobs" / f"{conv['job_name']}.yaml"
        if not jf.exists() or fingerprint(yaml.safe_load(jf.read_text())) != conv["fingerprint"]:
            raise ValueError(f"the job file {jf.name} is missing or no longer the reviewed variant")
        runs = _runs(d)
        if any(r.get("running") for r in runs if r["candidate_id"] == cid):
            raise ValueError("a RoboCasa run of this recipe is already going")
        try:
            act = _viewer("/api/active")
        except Exception as e:
            raise RuntimeError(f"ChefBot's run viewer is not reachable ({type(e).__name__}): start it, then try again")
        if act.get("running"):
            raise ValueError(f"the simulator is busy with another run ({act.get('name')}): wait for it or stop it")
        cost = min(float(max_cost or DEFAULT_MAX_COST), 10.0)
        model_budget.check(cost, f"RoboCasa run of '{conv['recipe']['title'][:40]}' (its LLM cap)")
        r = _viewer("/api/start", {"job": conv["job_name"], "max_cost": cost, "video": True, "seed": 0})
        if "id" not in r:
            raise RuntimeError(f"the run viewer refused: {r.get('error')}")
        entry = {"candidate_id": cid, "viewer_id": r["id"], "job": conv["job_name"], "fingerprint": conv["fingerprint"],
                 "setup_rev": cur_rev, "max_cost": cost, "started": time.time(),
                 "adaptations_accepted": len(conv["adapted"]["adaptations"]), "running": True, "recorded": False}
        _save_runs(d, runs + [entry])
        _trace(d, cid, "robocasa_start", f"you reviewed {entry['adaptations_accepted']} change(s) and started the "
               f"simulation: viewer run {r['id']} (job {conv['job_name']}, setup revision {cur_rev}, LLM cap ${cost:.2f})",
               output={k: entry[k] for k in ("viewer_id", "job", "fingerprint", "setup_rev", "max_cost")},
               kind="user", fn="server /api/robocasa/run -> run_live /api/start")
        return {**entry, "viewer_port": VIEWER_PORT}


def stop(sid: str, cid: str) -> dict:
    d = _sdir(sid)
    mine = [r for r in _runs(d) if r["candidate_id"] == cid and r.get("running")]
    if not mine:
        raise ValueError("no run of this recipe is going")
    _viewer("/api/stop", {"id": mine[-1]["viewer_id"]})
    _trace(d, cid, "robocasa_stop", f"you stopped viewer run {mine[-1]['viewer_id']}", kind="user",
           fn="server /api/robocasa/stop -> run_live /api/stop")
    return {"ok": True}


def _trim(steps: list[dict]) -> list[dict]:
    """The viewer's trace steps, smaller: each cell's text capped, the per-turn context table dropped."""
    out = []
    for st in steps:
        cells = [{k: (v[:3000] + ("…" if len(v) > 3000 else "") if k == "body" and isinstance(v, str) else v)
                  for k, v in c.items() if k != "ctx"} for c in st.get("cells") or []]
        out.append({k: st.get(k) for k in ("key", "num", "section", "role", "title", "meta", "summary", "bad", "turn",
                                           "video_s")} | {"cells": cells})
    return out


def _live_plan(run_dir: Path | None, beats: list[dict]) -> list[dict]:
    """The plan while the run is going (the viewer's story has it only once end.json exists): the planner's last
    accepted plan (planner.json) with the status changes the run has logged since (run.jsonl plan_edit)."""
    if not run_dir or not (run_dir / "planner.json").exists():
        return []
    try:
        calls = json.loads((run_dir / "planner.json").read_text()).get("calls") or []
    except ValueError:
        return []
    plan = next((c["plan"] for c in reversed(calls) if c.get("plan") and not c.get("refused")), None)
    if not plan:
        return []
    status = {st["id"]: st.get("status") for st in plan.get("steps") or []}
    if (run_dir / "run.jsonl").exists():
        for line in (run_dir / "run.jsonl").read_text().splitlines():
            if '"plan_edit"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            m = str(e.get("change") or "")
            if e.get("step") in status and m.startswith("status:") and "->" in m:
                status[e["step"]] = m.split("->", 1)[1].strip()
    out = []
    for st in plan.get("steps") or []:
        mine = [b for b in beats if b.get("step") == st["id"]]
        out.append({"id": st["id"], "goal": st.get("goal"), "status": status.get(st["id"]),
                    "first": mine[0]["turn"] if mine else None, "last": mine[-1]["turn"] if mine else None,
                    "failed": sum(1 for b in mine if not b.get("ok"))})
    return out


def run_status(sid: str, cid: str, full: bool = False) -> dict:
    """The latest run of this recipe: live state from the viewer, then (once ended) the verified outcome from the
    run's end.json, its cost recorded in the shared ledger exactly once. full: also the plan, the robot's actions
    (the viewer's own trace steps) and the camera frame/video paths, for the run view."""
    d = _sdir(sid)
    runs = _runs(d)
    mine = [r for r in runs if r["candidate_id"] == cid]
    if not mine:
        return {"status": "none"}
    e = mine[-1]
    data: dict = {}
    try:
        data = _viewer(f"/api/live?id={urllib.parse.quote(e['viewer_id'])}", timeout=20)
    except Exception as exc:
        data = {"error": f"{type(exc).__name__}: {exc}"}
    live = data.get("live") or {}
    if not live and e.get("run") and Path(e["run"]).exists():   # the viewer restarted: read the run folder instead
        try:
            data = _viewer(f"/api/run?path={urllib.parse.quote(e['run'])}", timeout=20)
        except Exception as exc:
            data = {"error": f"{type(exc).__name__}: {exc}"}
        live = {"running": False, "run": e["run"], "exit": None, "stage": "ended (read from the run folder)"}
    elif not live:
        live = {"running": bool(e.get("running")) and "no such run" not in str(data.get("error")),
                "error": data.get("error"), "exit": None if e.get("running") else e.get("exit")}
        if "no such run" in str(data.get("error")) and e.get("running"):
            e["running"], e["exit"] = False, "lost"       # the viewer restarted before the run had a folder
    run_dir = Path(live["run"]) if live.get("run") else (Path(e["run"]) if e.get("run") else None)
    running = bool(live.get("running"))
    out = {"status": "running" if running else "ended", "stage": live.get("stage"), "viewer_port": VIEWER_PORT,
           "viewer_id": e["viewer_id"], "run": run_dir.name if run_dir else None, "run_path": str(run_dir) if run_dir else None,
           "error": data.get("error") if not running else None, "exit": live.get("exit"), "started": e["started"],
           "elapsed_s": round((time.time() if running else e.get("ended") or time.time()) - e["started"], 1),
           "job": e["job"], "fingerprint": e.get("fingerprint"), "setup_rev": e.get("setup_rev"),
           "max_cost": e.get("max_cost"), "log": live.get("log"), "cmd": live.get("cmd"),
           "cost_usd": (data.get("header") or {}).get("cost")}
    if run_dir:
        e["run"] = str(run_dir)
    if full:
        story = data.get("story") or {}
        out.update(plan=story.get("plan") or _live_plan(run_dir, story.get("beats") or []), beats=story.get("beats") or [], steps=_trim(data.get("steps") or []),
                   header=data.get("header") or {}, items=story.get("items") or [],
                   video=data.get("video"), video_len=story.get("video_len"),
                   frame=str(run_dir / "live.jpg") if run_dir and (run_dir / "live.jpg").exists() else None,
                   result=story.get("result"))
    end = run_dir / "end.json" if run_dir else None
    if end and end.exists() and not running:
        ej = json.loads(end.read_text())
        gt = ej.get("ground_truth") or {}
        tot = ej.get("totals") or {}
        ran = run_dir / "job.yaml"
        ran_fp = fingerprint(yaml.safe_load(ran.read_text())) if ran.exists() else None
        out.update(status="ended", outcome=ej.get("outcome"), verified_success=gt.get("success"),
                   missing=gt.get("missing"), forbidden_present=gt.get("forbidden_present"), world=ej.get("world"),
                   cost_usd=tot.get("cost_usd"), sim_s=tot.get("sim_s"), wall_s=tot.get("wall_s"), turns=tot.get("turns"),
                   video=(run_dir / "video.mp4").exists(), replay_path=f"/?replay={run_dir.name}&jump=end",
                   executed_fingerprint=ran_fp, executed_matches_reviewed=(ran_fp == e.get("fingerprint")) if ran_fp else None)
        if full:
            out["video"] = str(run_dir / "video.mp4") if (run_dir / "video.mp4").exists() else None
        if not e.get("recorded"):
            model_budget.record("robocasa_run", tot.get("cost_usd"), run=run_dir.name, job=e["job"], candidate=cid)
            e["recorded"] = True
            _trace(d, cid, "robocasa_end", f"run {run_dir.name} ended: {ej.get('outcome')}; final-state check "
                   f"{'PASSED' if gt.get('success') else 'FAILED'}" + (f" (missing {gt.get('missing')})" if gt.get("missing") else ""),
                   output={"run": run_dir.name, "viewer_id": e["viewer_id"], "success": gt.get("success"),
                           "missing": gt.get("missing"), "forbidden_present": gt.get("forbidden_present"),
                           "executed_matches_reviewed": out["executed_matches_reviewed"]},
                   cost=tot.get("cost_usd"), kind="external", fn="chefbot run (end.json ground_truth)")
        e["running"] = False
        e.setdefault("ended", time.time())
    elif not running and (live.get("exit") is not None or e.get("exit") == "lost"):
        e["running"] = False
        e.setdefault("ended", time.time())
        e["exit"] = live.get("exit") if live.get("exit") is not None else e.get("exit")
        out["status"] = "failed"
        out["error"] = data.get("error") or out.get("error") or f"the run stopped (exit {e['exit']})"
        if not e.get("recorded"):     # no end.json: the calls the trace recorded are what it spent
            spent = (data.get("header") or {}).get("cost") or 0.0
            model_budget.record("robocasa_run", spent, run=run_dir.name if run_dir else None, job=e["job"],
                                candidate=cid, note="stopped before end.json: cost of the calls in its trace")
            e["recorded"] = True
            _trace(d, cid, "robocasa_end", f"viewer run {e['viewer_id']} stopped before it finished: {out['error']}",
                   output={"run": run_dir.name if run_dir else None, "viewer_id": e["viewer_id"], "exit": e["exit"]},
                   error=str(out["error"])[:500], cost=spent, kind="external", fn="chefbot run (stopped)")
    _save_runs(d, runs)
    return out


# ---------------------------------------------------------------- the run view: every stage in one place
def pipeline(sid: str, cid: str) -> dict:
    """Selected recipe -> constraint checks -> adaptations and job mapping -> execution plan -> robot actions ->
    final-state verification, each stage waiting / running / completed / blocked / failed, from the files each
    stage wrote. Nothing here runs anything."""
    d = _sdir(sid)
    st = _state(d)
    sel = json.loads((d / f"selection_{cid}.json").read_text()) if (d / f"selection_{cid}.json").exists() else None
    cf = d / f"robocasa_{cid}.json"
    conv = json.loads(cf.read_text()) if cf.exists() else None
    rs = run_status(sid, cid, full=True) if conv else {"status": "none"}
    demo = verified_demo()
    cur_rev = st.get("setup_current")

    def S(key, label, status, summary=""):
        return {"key": key, "label": label, "status": status, "summary": summary}
    stages = []
    stages.append(S("selected", "Selected recipe", "completed" if sel else "waiting",
                    (sel or {}).get("title") or ""))
    if not sel:
        chk = S("checks", "Constraint checks", "waiting")
    elif sel.get("plan_kind") != "validated":
        chk = S("checks", "Constraint checks", "blocked", "exploratory plan: a limitation switch is off")
    elif sel.get("unresolved_requirements"):
        chk = S("checks", "Constraint checks", "blocked", "not confirmed: " + ", ".join(sel["unresolved_requirements"]))
    else:
        chk = S("checks", "Constraint checks", "completed",
                f"as published: {sel.get('eligibility')}" + (f", {len(sel['blockers'])} issue(s) for this cook"
                                                             if sel.get("blockers") else ""))
    stages.append(chk)
    if not conv:
        stages.append(S("mapping", "Adaptations and job", "waiting"))
    elif not conv["adapted"]["compatible"]:
        stages.append(S("mapping", "Adaptations and job", "blocked",
                        f"{len(conv['adapted']['blockers'])} hard requirement(s) RoboCasa can't meet"))
    else:
        stages.append(S("mapping", "Adaptations and job", "completed",
                        f"{len(conv['adapted']['adaptations'])} labelled change(s) · job {conv['job_name']}"))
    rstat, started = rs.get("status"), rs.get("status") != "none"
    plan, beats, res = rs.get("plan") or [], rs.get("beats") or [], rs.get("result")
    failed = rstat == "failed"
    if not started:
        stages.append(S("plan", "Execution plan", "waiting", "made by ChefBot's planner when the run starts"))
    elif plan:
        stages.append(S("plan", "Execution plan", "completed", f"{len(plan)} steps"))
    else:
        stages.append(S("plan", "Execution plan", "failed" if failed or rstat == "ended" else "running",
                        "planning" if rstat == "running" else "no plan was made"))
    if not started or (not beats and rstat == "running" and not plan):
        stages.append(S("actions", "Robot actions", "waiting"))
    elif rstat == "running":
        stages.append(S("actions", "Robot actions", "running", f"{len(beats)} action(s)"))
    else:
        stages.append(S("actions", "Robot actions", "failed" if failed else "completed",
                        f"{len(beats)} action(s)" + (": stopped" if failed else "")))
    if rs.get("outcome") is not None:
        stages.append(S("verify", "Final-state verification", "completed" if rs.get("verified_success") else "failed",
                        "every check passed" if rs.get("verified_success") else "missing: " + "; ".join(rs.get("missing") or [])
                        + ("; forbidden: " + "; ".join(rs.get("forbidden_present") or []) if rs.get("forbidden_present") else "")))
    else:
        stages.append(S("verify", "Final-state verification", "blocked" if failed else "waiting",
                        "the run stopped before the check" if failed else ""))
    if not started and conv and conv["adapted"]["compatible"]:
        stages[2]["needs_review"] = True
    return {"session_id": sid, "candidate_id": cid, "stages": stages, "selection": sel, "conversion": conv,
            "setup": {"rev": conv.get("setup_rev") if conv else None, "current_rev": cur_rev,
                      "profile": next((x.get("profile") for x in st.get("setups") or [] if x["rev"] == cur_rev), st.get("profile")),
                      "stale": bool(conv) and conv.get("setup_rev") != cur_rev},
            "run": rs, "demo": demo, "viewer_port": VIEWER_PORT, "budget": model_budget.status(),
            "runs": [{k: r.get(k) for k in ("viewer_id", "job", "started", "running", "run", "exit")} for r in _runs(d)
                     if r["candidate_id"] == cid]}
