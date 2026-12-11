"""scripts/run_story.py: a run folder told as a story for the live viewer's Story view (no LLM, no simulator)."""

import json

import yaml

from chefbot.scripts.run_story import build_story

JOB = {"name": "web_frittata", "goal": "a frittata", "prompt": "Cook this recipe from the web.\n\nFrittata\n\nIngredients\n- eggs",
       "source": {"url": "https://example.test/frittata", "swapped": ["8 eggs -> egg", "egg cracker -> egg cracker"],
                  "left_out": ["Salt"]},
       "robocasa": {"objects": [{"name": "egg", "category": "egg"}, {"name": "pan", "category": "pan"}],
                    "success": {"require": [r"(cracked_)?egg(_\d+)?: on plate"], "forbid": [r"burner_\w+: on", "burnt"]}}}


def _run(tmp_path):
    run = tmp_path / "2026-12-06_000000_web_frittata_robocasa_s0"
    run.mkdir()
    (run / "job.yaml").write_text(yaml.safe_dump(JOB))
    (run / "start.json").write_text(json.dumps({"env": "robocasa", "task": "web_frittata"}))
    (run / "end.json").write_text(json.dumps({
        "outcome": "finished", "summary": "Done.", "world": ["egg: on plate", "egg: cracked (out of its shell)", "pan: on counter_1"],
        "ground_truth": {"success": True, "missing": [], "forbidden_present": []},
        "totals": {"turns": 2, "errors": 1, "cost_usd": 0.1, "sim_s": 61.2, "wall_s": 30},
        "live_plan": {"goal": "one-egg frittata", "steps": [{"id": "s1", "goal": "crack the egg", "status": "done"}]}}))
    acts = [{"kind": "action", "turn": 1, "step": "s1", "reasoning": "Grab the egg.", "tool": "pick_up",
             "result": {"success": False, "message": "pick_up(\"egg\"): unreachable"}, "t": 5.0},
            {"kind": "action", "turn": 2, "step": "s1", "reasoning": "Crack it.", "tool": "crack",
             "result": {"success": True, "message": "crack(\"pan\"): success"}, "t": 9.0}]
    (run / "run.jsonl").write_text("\n".join(json.dumps(a) for a in acts) + "\n")
    (run / "video_marks.json").write_text(json.dumps({"fps": 20, "marks": [{"turn": 1, "s": 1.0}, {"turn": 2, "s": 4.5}]}))
    return run


def test_the_story_of_a_finished_run(tmp_path):
    st = build_story(_run(tmp_path), None, None, None)
    assert st["typed"] == "frittata" and st["recipe"]["title"] == "Frittata" and st["recipe"]["url"].endswith("/frittata")
    fates = {i["recipe"]: i["fate"] for i in st["items"]}
    assert fates == {"8 eggs": "used", "egg cracker": "not needed here", "Salt": "left out"}  # RoboCasa: no cracker object
    assert st["plan"] == [{"id": "s1", "goal": "crack the egg", "status": "done", "first": 1, "last": 2, "s0": 1.0, "failed": 1}]
    assert [(b["turn"], b["s"], b["ok"]) for b in st["beats"]] == [(1, 1.0, False), (2, 4.5, True)]
    r = st["result"]
    assert r["success"] and r["food"] == ["egg: on plate", "egg: cracked (out of its shell)"]
    assert [c["rule"] for c in r["checks"]] == ["egg: on plate", "none of: a burner left on, burnt"]


def test_a_run_that_has_not_started_yet_is_only_the_request():
    st = build_story(None, None, None, "pasta")
    assert st["typed"] == "pasta" and not st["recipe"] and not st["plan"] and not st["beats"] and st["result"] is None
