"""The recipe agent -> ChefBot's RoboCasa executor: the selected recipe's validated handoff becomes a RoboCasa job
(recipe_ir.to_robocasa), the user reviews its adaptations, and an explicit Run starts it through ChefBot's run viewer
(chefbot/scripts/run_live.py /api/start). No new search: the job is built from the handoff file of the selection.

Spend: a run's LLM budget is checked against the shared ledger (model_budget, RECIPE_MODEL_BUDGET_USD) before it
starts, and its actual cost (end.json totals.cost_usd) is recorded there once it ends.

Files, per conversation (runs/agent/<sid>/): robocasa_<cid>.json (the conversion), robocasa_runs.json (runs started).
The job itself goes to <ChefBot>/chefbot/jobs/<job_name>.yaml, where the viewer reads it.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from . import model_budget
from .capability import cue_operations
from .orchestrator import STATE_ROOT

CHEFBOT = Path(os.environ.get("CHEFBOT_REPO") or Path(__file__).resolve().parents[2])
VIEWER = os.environ.get("CHEFBOT_VIEWER", "http://127.0.0.1:8791")
VIEWER_PORT = int(VIEWER.rsplit(":", 1)[-1].split("/")[0]) if VIEWER.count(":") >= 2 else 8791
PROFILE_NAME = "chefbot_robocasa"
DEFAULT_MAX_COST = 2.0


def _viewer(path: str, body: dict | None = None, timeout: float = 10) -> dict:
    req = urllib.request.Request(VIEWER + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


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
    conv = convert(h, ops_of=cue_operations)
    conv["handoff_file"] = hf.name
    conv["mapped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if conv["job"]:
        jf = CHEFBOT / "chefbot" / "jobs" / f"{conv['job_name']}.yaml"
        jf.write_text(job_yaml(conv))
        conv["job_file"] = str(jf)
    (d / f"robocasa_{cid}.json").write_text(json.dumps(conv, indent=1, ensure_ascii=False))
    return conv


def _runs(d: Path) -> list[dict]:
    f = d / "robocasa_runs.json"
    return json.loads(f.read_text()) if f.exists() else []


def run(sid: str, cid: str, accept: bool, max_cost: float | None = None) -> dict:
    d = _sdir(sid)
    cf = d / f"robocasa_{cid}.json"
    if not cf.exists():
        raise ValueError("map the recipe to RoboCasa first")
    conv = json.loads(cf.read_text())
    if not conv["adapted"]["compatible"] or not conv.get("job_name"):
        raise ValueError("not executable in RoboCasa: " + "; ".join(b["why"] for b in conv["adapted"]["blockers"]))
    if conv["adapted"]["adaptations"] and not accept:
        raise ValueError("review the adaptations and confirm them before running the adapted variant")
    if any(r.get("running") for r in _runs(d) if r["candidate_id"] == cid):
        raise ValueError("a RoboCasa run of this recipe is already going")
    cost = min(float(max_cost or DEFAULT_MAX_COST), 10.0)
    model_budget.check(cost, f"RoboCasa run of '{conv['recipe']['title'][:40]}' (its LLM cap)")
    r = _viewer("/api/start", {"job": conv["job_name"], "max_cost": cost, "video": True, "seed": 0})
    if "id" not in r:
        raise RuntimeError(f"the run viewer refused: {r.get('error')}")
    entry = {"candidate_id": cid, "viewer_id": r["id"], "job": conv["job_name"], "max_cost": cost, "started": time.time(),
             "adaptations_accepted": len(conv["adapted"]["adaptations"]), "running": True, "recorded": False}
    runs = _runs(d) + [entry]
    (d / "robocasa_runs.json").write_text(json.dumps(runs, indent=1))
    return {**entry, "viewer_port": VIEWER_PORT, "live_path": "/", "back_path": "/back"}


def run_status(sid: str, cid: str) -> dict:
    """The latest run of this recipe: live state from the viewer, then (once ended) the verified outcome from the
    run's end.json, and its cost recorded in the shared ledger exactly once."""
    d = _sdir(sid)
    runs = _runs(d)
    mine = [r for r in runs if r["candidate_id"] == cid]
    if not mine:
        return {"status": "none"}
    e = mine[-1]
    try:
        live = _viewer(f"/api/live?id={e['viewer_id']}").get("live") or {}
    except Exception as exc:
        live = {"error": f"{type(exc).__name__}: {exc}"}
    run_dir = Path(live["run"]) if live.get("run") else (Path(e["run"]) if e.get("run") else None)
    out = {"status": "running" if live.get("running") else "ended", "stage": live.get("stage"), "viewer_port": VIEWER_PORT,
           "viewer_id": e["viewer_id"], "run": run_dir.name if run_dir else None, "error": live.get("error")}
    if run_dir:
        e["run"] = str(run_dir)
    end = run_dir / "end.json" if run_dir else None
    if end and end.exists() and not live.get("running"):
        ej = json.loads(end.read_text())
        gt = ej.get("ground_truth") or {}
        tot = ej.get("totals") or {}
        out.update(status="ended", outcome=ej.get("outcome"), verified_success=gt.get("success"),
                   missing=gt.get("missing"), forbidden_present=gt.get("forbidden_present"), world=ej.get("world"),
                   cost_usd=tot.get("cost_usd"), sim_s=tot.get("sim_s"), wall_s=tot.get("wall_s"), turns=tot.get("turns"),
                   video=(run_dir / "video.mp4").exists(), replay_path=f"/?replay={run_dir.name}&jump=end")
        if not e.get("recorded"):
            model_budget.record("robocasa_run", tot.get("cost_usd"), run=run_dir.name, job=e["job"], candidate=cid)
            e["recorded"] = True
        e["running"] = False
    elif not live.get("running") and live.get("exit") is not None:
        e["running"] = False   # stopped before an end.json: its cost is unknown here (see the viewer's log)
        out["cost_usd"] = None
    (d / "robocasa_runs.json").write_text(json.dumps(runs, indent=1))
    return out
