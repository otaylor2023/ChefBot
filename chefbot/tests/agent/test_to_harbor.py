"""scripts/to_harbor.py + harbor_page.py: a ChefBot run -> a Harbor trial (ATIF trajectory) -> a page (no LLM, no sim)."""

import json

from chefbot.scripts.harbor_page import build as build_page
from chefbot.scripts.to_harbor import export
from chefbot.tests.agent.test_run_view import _run


def test_a_run_becomes_a_harbor_trial_with_the_kitchen_in_each_step(tmp_path):
    tdir = export(_run(tmp_path), tmp_path / "jobs")
    traj = json.loads((tdir / "agent" / "trajectory.json").read_text())
    assert traj["schema_version"] == "ATIF-v1.7" and [s["step_id"] for s in traj["steps"]] == list(range(1, len(traj["steps"]) + 1))
    assert [s["message"] for s in traj["steps"] if s["source"] == "system"] == ["SYS"]   # the executor's prompt
    turn = [s for s in traj["steps"] if (s.get("extra") or {}).get("turn") == 2][0]
    assert turn["tool_calls"][0]["function_name"] == "place"
    obs = turn["observation"]["results"][0]
    text = obs["content"] if isinstance(obs["content"], str) else obs["content"][0]["text"]
    assert obs["source_call_id"] == turn["tool_calls"][0]["tool_call_id"] and "+ egg: on plate" in text
    # the kitchen map after the turn: the agent's belief against the truth, as text, an image and extra.map
    assert "the agent's belief" in text and turn["extra"]["map"]["diff"]
    assert any(c.get("type") == "image" and c["source"]["path"].startswith("maps/") for c in obs["content"] if isinstance(c, dict))
    assert turn["extra"]["success_check"]["success"] is True and turn["extra"]["kitchen"][1] == "egg: on plate"
    assert (tdir / "verifier" / "reward.txt").read_text() == "1\n"
    res = json.loads((tdir / "result.json").read_text())
    assert res["verifier_result"] == {"rewards": {"reward": 1.0}} and res["trial_name"] == tdir.name
    assert "egg: on plate" in build_page(tdir).read_text()


def test_the_code_map_lands_on_the_step_that_ran_it(tmp_path):
    run = _run(tmp_path)
    cook = tmp_path / "cook" / "x"
    cook.mkdir(parents=True)
    (cook / "summary.json").write_text(json.dumps({"run": str(run)}))
    (cook / "code_3.json").write_text(json.dumps({
        "funcs": [["chefbot/agent/harnesses/plan_loop/runner.py", "AgentRunner.run", 10],
                  ["chefbot/environments/symbolic/world.py", "World.place", 20]],
        "steps": [{"label": "exec", "calls": {"0": 1}, "reads": {}},
                  {"label": "turn2", "calls": {"1": 5}, "reads": {"chefbot/jobs/x.yaml": 1}}]}))
    tdir = export(run, tmp_path / "jobs")
    traj = json.loads((tdir / "agent" / "trajectory.json").read_text())
    code = traj["extra"]["repo_code"]
    assert code["unplaced"] == [] and "chefbot/environments/symbolic/world.py" in code["files"]
    turn = [s for s in traj["steps"] if (s.get("extra") or {}).get("turn") == 2][0]
    (fid, n), = turn["extra"]["repo_code"]["calls"].items()
    assert code["funcs"][int(fid)][1] == "World.place" and n == 5 and turn["extra"]["repo_code"]["reads"] == {"chefbot/jobs/x.yaml": 1}
    sysstep = [s for s in traj["steps"] if s["source"] == "system"][0]
    assert code["funcs"][int(next(iter(sysstep["extra"]["repo_code"]["calls"])))][1] == "AgentRunner.run"
    assert "perStep" in build_page(tdir).read_text()
