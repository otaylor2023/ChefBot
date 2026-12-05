"""scripts/run_view.py: a run folder -> the kitchen, plan and success check at every turn (no LLM, no simulator)."""

import json

from chefbot.scripts.run_view import apply_diff, build, build_index, load_run


def test_a_removed_line_is_found_even_after_its_timer_moved_on():
    # the log skips timer-only changes: 'burner_1: on (for 0:00)' is removed as 'burner_1: on (for 3:34)'
    world = ["held: nothing", "burner_1: on (for 0:00)", "fridge: closed"]
    assert apply_diff(world, ["- burner_1: on (for 3:34)", "+ burner_1: off"]) == ["held: nothing", "burner_1: off", "fridge: closed"]


def _run(tmp_path):
    job = tmp_path / "job.yaml"
    job.write_text("symbolic:\n  success:\n    require: ['egg: on plate']\n    forbid: ['burner_\\w+: on']\n")
    run = tmp_path / "run"
    (run / "requests").mkdir(parents=True)
    (run / "start.json").write_text(json.dumps({"task": "t", "task_file": str(job), "env": "symbolic", "seed": 0,
                                                "world": ["held: nothing", "egg: on counter", "burner_1: off"]}))
    (run / "end.json").write_text(json.dumps({"outcome": "finished", "world": ["held: nothing", "egg: on plate", "burner_1: off"],
                                              "totals": {"turns": 2}, "ground_truth": {"success": True}}))
    act = {"kind": "action", "step": "s1", "args": {}, "result": {"success": True, "message": "ok"}, "data": {}, "plan_diff": []}
    lines = [{"t": 0, "turn": 0, "kind": "plan_edit", "step": None, "change": "new plan: 1 steps"},
             {**act, "t": 1, "turn": 1, "tool": "turn_on", "world_diff": ["- burner_1: off", "+ burner_1: on (for 0:00)"]},
             {"t": 1, "turn": 1, "kind": "plan_edit", "step": "s1", "change": "status: pending -> active"},
             {**act, "t": 2, "turn": 2, "tool": "place", "world_diff": ["- egg: on counter", "+ egg: on plate",
                                                                         "- burner_1: on (for 0:40)", "+ burner_1: off"]}]
    (run / "run.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    (run / "planner.json").write_text(json.dumps({"calls": [{"kind": "plan", "turn": 0, "plan": {"steps": [
        {"id": "s1", "goal": "cook", "done_when": "egg: on plate"}]}}]}))
    (run / "requests" / "0001.json").write_text(json.dumps({"turn": 1, "messages": [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK STATE 1"}], "tools": [],
        "response": {"usage": {"prompt_tokens": 10, "cost": 0.01}, "choices": [{"message": {"content": "on"}}]}}))
    return run


def test_each_turn_has_its_kitchen_plan_and_success_check(tmp_path):
    d = load_run(_run(tmp_path))
    t1, t2 = d["turns"][1], d["turns"][2]
    assert t1["world"] == ["held: nothing", "egg: on counter", "burner_1: on (for 0:00)"]
    assert t1["plan"][0]["status"] == "active" and t1["request"]["state"] == "TASK STATE 1"
    assert t1["goal"]["success"] is False and t1["goal"]["forbid"][0][1] == ["burner_1: on (for 0:00)"]
    assert t2["goal"]["success"] is True and d["rebuilt_ok"] and d["system"] == "SYS"


def test_pages_build_for_a_run_and_for_the_runs_folder(tmp_path):
    run = _run(tmp_path)
    assert "TASK STATE 1" in build(run).read_text()
    index = build_index(tmp_path).read_text()
    assert '"name": "run"' in index and '"view": true' in index


def test_the_page_finds_the_recipe_search_its_job_came_from(tmp_path):
    # 2026-11-27: the run page started at the robot's first turn, with no search, chosen page or planner chat
    find = tmp_path / "recipe_planning" / "runs" / "find" / "2026-11-20_143729_uova"
    find.mkdir(parents=True)
    (find / "recipe.meta.json").write_text(json.dumps({"dish": "uova in purgatorio", "url": "https://example/uova"}))
    (find / "candidates.json").write_text(json.dumps([{"url": "https://example/uova", "kept": True, "reason": "ok"}]))
    (find / "search.json").write_text(json.dumps({"model": "m", "messages": [
        {"role": "system", "content": "find pages"}, {"role": "user", "content": "Dish: uova in purgatorio"}], "reply": "{}"}))
    run = _run(tmp_path)
    job = tmp_path / "job.yaml"
    job.write_text(f"# Made by chefbot/scripts/web_job.py from {find}: no hand-written plan\n" + job.read_text()
                   + "prompt: cook it\nsource: {url: 'https://example/uova'}\n")
    o = load_run(run)["origin"]
    assert o["dish"] == "uova in purgatorio" and o["chosen"]["url"] == "https://example/uova"
    assert [s["id"] for s in o["stages"]] == ["search", "pages"] and o["job"]["prompt"] == "cook it"
    assert o["stages"][0]["messages"][1] == {"role": "user", "text": "Dish: uova in purgatorio"}
    assert "How it started" in build(run).read_text()
