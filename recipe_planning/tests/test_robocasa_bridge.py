"""recipe_agent.robocasa_bridge: exactly the reviewed variant runs, once; the run view's stages come from the files."""
import json

import pytest
import yaml

from recipe_agent import model_budget
from recipe_agent import robocasa_bridge as RB
from test_to_robocasa import FRIED


@pytest.fixture
def env(tmp_path, monkeypatch):
    sid, cid = "s1", "r_x"
    d = tmp_path / "agent" / sid
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"id": sid, "setup_current": 2, "profile": "chefbot_robocasa",
                                              "setups": [{"rev": 2, "profile": "chefbot_robocasa"}], "selections": []}))
    h = {**FRIED, "run_id": sid, "candidate_id": cid, "profile": "chefbot_robocasa v1"}
    (d / f"handoff_{cid}.json").write_text(json.dumps(h))
    (d / f"selection_{cid}.json").write_text(json.dumps({"id": cid, "title": "Za'atar fried eggs", "plan_kind": "validated",
                                                         "eligibility": "blocked", "blockers": [], "unresolved_requirements": []}))
    (tmp_path / "repo" / "chefbot" / "jobs").mkdir(parents=True)
    calls = []
    viewer = {"active": {}}

    def fake(path, body=None, timeout=10):
        calls.append((path, body))
        if path == "/api/active":
            return viewer["active"]
        if path == "/api/start":
            viewer["active"] = {"running": True, "name": body["job"]}
            return {"id": "v1"}
        if path.startswith("/api/live"):
            return {"live": {"running": True, "stage": "plan", "run": None}, "steps": [], "story": {}, "header": {"cost": 0.01}}
        return {}
    monkeypatch.setattr(RB, "STATE_ROOT", tmp_path / "agent")
    monkeypatch.setattr(RB, "CHEFBOT", tmp_path / "repo")
    monkeypatch.setattr(RB, "DEMO_FILE", tmp_path / "none.json")
    monkeypatch.setattr(RB, "_viewer", fake)
    monkeypatch.setattr(model_budget, "LEDGER", tmp_path / "ledger.jsonl")
    return {"sid": sid, "cid": cid, "d": d, "calls": calls, "viewer": viewer, "tmp": tmp_path}


def test_map_freezes_the_variant_under_its_fingerprint(env):
    c = RB.map_selection(env["sid"], env["cid"])
    assert c["job_name"].endswith(c["fingerprint"][:8]) and c["setup_rev"] == 2
    jf = env["tmp"] / "repo" / "chefbot" / "jobs" / f"{c['job_name']}.yaml"
    assert RB.fingerprint(yaml.safe_load(jf.read_text())) == c["fingerprint"]
    assert RB.map_selection(env["sid"], env["cid"])["fingerprint"] == c["fingerprint"]   # same recipe, same variant


def test_start_needs_review_same_variant_same_setup_and_runs_once(env):
    c = RB.map_selection(env["sid"], env["cid"])
    with pytest.raises(ValueError, match="review"):
        RB.run(env["sid"], env["cid"], accept=False)
    with pytest.raises(ValueError, match="changed after you reviewed"):
        RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed="0" * 64, setup_rev_reviewed=2)
    with pytest.raises(ValueError, match="another setup revision"):
        RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=1)
    r = RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=2)
    assert r["viewer_id"] == "v1" and [p for p, _ in env["calls"]].count("/api/start") == 1
    with pytest.raises(ValueError, match="already going"):
        RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=2)
    trace = [json.loads(l) for l in (env["d"] / f"robocasa_{env['cid']}" / "trace.jsonl").read_text().splitlines()]
    assert [e["stage"] for e in trace] == ["robocasa_map", "robocasa_start"] and trace[1]["output"]["viewer_id"] == "v1"


def test_simulator_busy_with_another_run_refuses(env):
    c = RB.map_selection(env["sid"], env["cid"])
    env["viewer"]["active"] = {"running": True, "name": "web_frittata"}
    with pytest.raises(ValueError, match="busy"):
        RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=2)


def test_a_setup_change_after_mapping_blocks_the_start(env):
    c = RB.map_selection(env["sid"], env["cid"])
    st = json.loads((env["d"] / "state.json").read_text())
    st["setup_current"] = 3
    (env["d"] / "state.json").write_text(json.dumps(st))
    with pytest.raises(ValueError, match="setup changed"):
        RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=2)
    assert RB.pipeline(env["sid"], env["cid"])["setup"]["stale"] is True


def test_pipeline_stages(env):
    p = RB.pipeline(env["sid"], env["cid"])
    assert [s["status"] for s in p["stages"]] == ["completed", "completed", "waiting", "waiting", "waiting", "waiting"]
    c = RB.map_selection(env["sid"], env["cid"])
    p = RB.pipeline(env["sid"], env["cid"])
    assert p["stages"][2]["status"] == "completed" and p["stages"][2].get("needs_review")
    RB.run(env["sid"], env["cid"], accept=True, fingerprint_reviewed=c["fingerprint"], setup_rev_reviewed=2)
    p = RB.pipeline(env["sid"], env["cid"])
    assert p["run"]["status"] == "running" and p["stages"][3]["status"] == "running"


def test_unconfirmed_hard_requirement_blocks_the_mapping(env):
    f = env["d"] / f"selection_{env['cid']}.json"
    sel = json.loads(f.read_text())
    sel["unresolved_requirements"] = ["vegan"]
    f.write_text(json.dumps(sel))
    c = RB.map_selection(env["sid"], env["cid"])
    assert c["adapted"]["compatible"] is False and c["job"] is None
    assert any(b["subject"] == "vegan" for b in c["adapted"]["blockers"])



def test_a_violated_hard_diet_constraint_blocks_the_mapping(env):
    """A vegan request and a recipe with eggs: the handoff's dietary blocker is never mapped away by the variant."""
    f = env["d"] / f"handoff_{env['cid']}.json"
    h = json.loads(f.read_text())
    h["remaining_blockers"] = [{"dimension": "dietary", "verdict": "fail", "constraint_id": "c1", "subject": "4 large eggs",
                                "explanation": "'eggs' conflicts with vegan", "change_needed": "x"},
                               {"dimension": "inventory", "verdict": "fail", "constraint_id": "kitchen:i2", "subject": "egg",
                                "explanation": "egg: needs 4, kitchen has 1", "change_needed": "x"}]
    f.write_text(json.dumps(h))
    c = RB.map_selection(env["sid"], env["cid"])
    assert c["adapted"]["compatible"] is False and c["job"] is None
    bl = c["adapted"]["blockers"]
    assert any(b["kind"] == "request" and "vegan" in b["why"] for b in bl)
    assert not any("kitchen has 1" in b["why"] for b in bl)        # a kitchen gap is still the variant's to adapt

# ---------------------------------------------------------------- prepare: cheap check first, progress, cancel
class _Cand:
    id, title, url, ir_status, ir, content_hash = "r_x", "Noodles", "https://example.org/noodles", "none", None, "h"


class _Sess:
    """Just what prepare() touches; select() stands in for the IR extraction (hooks are driven like the meter's)."""
    def __init__(self, d, select):
        self.dir, self.s, self._select = d, {"id": d.name}, select
        self.prof = type("P", (), {"name": RB.PROFILE_NAME})()
        self.corpus = type("C", (), {"page": staticmethod(lambda url: None)})()

    def cand(self, cid):
        return _Cand()

    def select(self, cid, hooks=None):
        return self._select(hooks)


def _wait(d, cid):
    import time
    for _ in range(200):
        st = RB.prepare_status(d, cid)
        if st["status"] != "running":
            return st
        time.sleep(0.02)
    raise AssertionError("prepare did not finish")


def test_quick_blocker_shows_at_once_without_an_extraction(env, monkeypatch):
    RB.PREP.clear()
    called = []
    monkeypatch.setattr(RB, "quick_check", lambda s, c, req=None: {"status": "incompatible", "basis": "page",
                        "blockers": [{"subject": "rice", "why": "no rice object"}], "n_blockers": 1, "adaptations": 0})
    s = _Sess(env["d"], lambda h: called.append(1) or {"plan_kind": "blocked"})
    st = RB.prepare(s, env["cid"])
    assert st["status"] == "blocked_quick" and not called          # no model call, nothing spent
    assert RB.pipeline(env["sid"], env["cid"])["prepare"]["status"] == "blocked_quick"
    RB.prepare(s, env["cid"], force=True)
    st = _wait(env["d"], env["cid"])
    assert called and st["status"] == "done"                        # "Run the detailed check anyway"


def test_prepare_reports_attempts_and_cancel_stops_the_next_call(env, monkeypatch):
    import threading
    RB.PREP.clear()
    monkeypatch.setattr(RB, "quick_check", lambda s, c, req=None: {"status": "needs_check", "basis": "page",
                        "blockers": [], "n_blockers": 0, "adaptations": 1})
    go = threading.Event()

    def select(h):
        from recipe_agent.llm import Cancelled
        h["on_call"]("start", {"kind": "extract", "n": 1})
        go.wait(2)
        h["on_call"]("end", {"kind": "extract", "error": "truncated", "latency_s": 1.0, "cost_usd": 0.01})
        if h["cancel"].is_set():
            raise Cancelled("cancelled")
        return {"plan_kind": "validated"}
    s = _Sess(env["d"], select)
    assert RB.prepare(s, env["cid"])["status"] == "running"
    assert RB.prepare(s, env["cid"])["status"] == "running"        # a second click joins, it does not start another
    RB.cancel_prepare(env["sid"], env["cid"])
    go.set()
    st = _wait(env["d"], env["cid"])
    assert st["status"] == "cancelled" and st["attempts"][0]["error"] == "truncated"
    assert sum(json.loads(l)["cost_usd"] for l in model_budget.LEDGER.read_text().splitlines()) == pytest.approx(0.01)


def test_prepare_left_running_by_a_restart_reads_as_interrupted(env, monkeypatch):
    RB.PREP.clear()
    f = RB._prep_file(env["d"], env["cid"])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"status": "running", "started": 1.0, "attempts": []}))
    assert RB.prepare_status(env["d"], env["cid"])["status"] == "interrupted"


BUTTERY = None


def _buttery(sid, cid, profile):
    from test_to_robocasa import handoff
    h = handoff("Buttered onions", [("1 onion", "onion", 1, "count", False), ("1 Tbsp butter", "butter", 14.787, "ml", False)],
                ["Melt the butter in a skillet over medium heat.", "Add the onion and cook until soft.", "Transfer to a plate."],
                equipment=["stovetop", "skillet"])
    return {**h, "run_id": sid, "candidate_id": cid, "profile": f"{profile} v1",
            "remaining_blockers": [{"dimension": "dietary", "verdict": "fail", "constraint_id": "c1", "subject": "1 Tbsp butter",
                                    "explanation": "'butter' conflicts with vegan", "change_needed": "x"}]}


@pytest.mark.parametrize("profile", ["chefbot_robocasa", "chefbot_robocasa_abstract"])
def test_a_vegan_conflict_is_never_mapped_away_in_either_mode(env, profile):
    """Physical mode would OMIT the butter (no RoboCasa model), which would make the variant look vegan: a different
    meal than the person asked about. Abstract mode keeps the butter as a pantry add. Both must block on the request."""
    from recipe_ir.to_robocasa import convert
    from recipe_agent.capability import cue_operations
    h = _buttery(env["sid"], env["cid"], profile)
    (env["d"] / f"handoff_{env['cid']}.json").write_text(json.dumps(h))
    st = json.loads((env["d"] / "state.json").read_text())
    st["profile"], st["setups"][0]["profile"] = profile, profile
    (env["d"] / "state.json").write_text(json.dumps(st))
    plain = convert(h, RB.rc_profile(profile), ops_of=cue_operations)       # the converter alone: no request in it
    butter = next(m for m in plain["mapping"] if "butter" in m["line"])
    assert butter["how"] == ("omitted" if profile == "chefbot_robocasa" else "abstract")
    assert plain["adapted"]["compatible"]                                     # ...so the variant WOULD map without the fix
    c = RB.map_selection(env["sid"], env["cid"])
    assert c["adapted"]["compatible"] is False and c["job"] is None and c["job_name"] is None
    assert any(b["kind"] == "request" and "vegan" in b["why"] and "butter" in b["subject"] for b in c["adapted"]["blockers"])
    assert not list((env["tmp"] / "repo" / "chefbot" / "jobs").glob("*.yaml"))   # no job file was written
