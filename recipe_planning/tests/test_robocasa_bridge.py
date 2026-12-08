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
