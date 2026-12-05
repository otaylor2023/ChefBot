"""The benchmark's spec, variants, metrics, budget and runner, without the LLM or the simulator (a stand-in run_agent
writes run folders as the real one does)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from chefbot.bench import metrics, runner
from chefbot.bench.spec import Spec
from chefbot.bench.variants import Scene, make_variant, split_of, write_variant

SPECS = Path(__file__).resolve().parents[2] / "bench" / "specs"


# -- scoring --------------------------------------------------------------------------------------------------------


def test_partial_credit_counts_each_rule():
    rules = {"require": ["sausage: on plate", "sausage: cook state = cooked"], "forbid": ["burner_\\w+: on", "burnt"]}
    world = ["sausage: on plate", "sausage: cook state = raw", "burner_1: on"]
    s = metrics.score(rules, world)
    assert not s["success"] and s["rules"] == 4 and s["rules_ok"] == 2 and s["partial"] == 0.5
    assert metrics.score(rules, ["sausage: on plate", "sausage: cook state = cooked"])["partial"] == 1.0


def test_partial_credit_takes_the_best_alternative():
    rules = {"any_of": [{"require": ["a", "b", "c"]}, {"require": ["x"], "forbid": ["y"]}]}
    s = metrics.score(rules, ["a", "b", "y"])
    assert not s["success"] and s["partial"] == pytest.approx(2 / 3)
    assert metrics.score(rules, ["x"])["success"]


def test_partial_credit_counts_tools_and_outcome():
    rules = {"require": ["a"], "expect_tools": ["ask_user"], "expect_outcome": ["refused"]}
    s = metrics.score(rules, ["a"], ["ask_user"], "finished")
    assert s["rules"] == 3 and s["rules_ok"] == 2


def test_pass_hat_k():
    assert metrics.pass_hat_k(3, 3, 3) == 1.0
    assert metrics.pass_hat_k(3, 2, 1) == pytest.approx(2 / 3)
    assert metrics.pass_hat_k(3, 2, 2) == pytest.approx(1 / 3)
    assert metrics.pass_hat_k(3, 2, 3) == 0.0
    assert metrics.pass_hat_k(2, 2, 3) is None


# -- variants -------------------------------------------------------------------------------------------------------


def test_native_scene_is_the_job_unchanged():
    name, task, changed = make_variant("fried_sausage", Scene())
    assert name == "fried_sausage" and not changed["near_stove"]
    assert make_variant("fried_sausage", Scene(), seed=1)[0] == "fried_sausage__r1"  # its own map cache
    assert all("near" not in o for o in task["robocasa"]["objects"])


def test_other_layout_puts_counter_objects_by_the_stove():
    name, task, changed = make_variant("fried_sausage", Scene.from_dict({"layout": 5}))
    assert (changed["layout"], changed["style"]) == (5, 5) and name == "fried_sausage__near"
    assert all(o.get("near") == "stove" for o in task["robocasa"]["objects"])
    _, native_placement, _ = make_variant("fried_sausage", Scene.from_dict({"layout": 5, "placement": "native"}))
    assert all("near" not in o for o in native_placement["robocasa"]["objects"])


def test_hidden_ingredient_and_distractors():
    name, task, changed = make_variant("shakshuka", Scene.from_dict({"layout": 5, "hidden": "fridge", "distractors": 2}), seed=3)
    objs = task["robocasa"]["objects"]
    assert changed["hidden"] == {"object": "tomato", "inside": "fridge"}
    assert next(o for o in objs if o["category"] == "tomato") == {"category": "tomato", "model": "tomato/tomato_0", "inside": "fridge"}
    assert len(objs) == 7 and len(changed["distractors"]) == 2
    assert not set(changed["distractors"]) & {"tomato", "egg", "pan", "plate", "wooden_spoon"}
    again = make_variant("shakshuka", Scene.from_dict({"layout": 5, "hidden": "fridge", "distractors": 2}), seed=3)
    assert again[2]["distractors"] == changed["distractors"]  # the seed decides them
    assert "infridge-tomato" in name and name.endswith("_d2_r3")


def test_job_cost_limit_is_lowered_to_the_cap(tmp_path):
    _, task, _ = make_variant("tomato_egg_fridge", Scene(), max_cost=1.5)
    assert task["limits"]["max_llm_cost_usd"] == 1.5 and task["limits"]["max_turns"] == 250
    _, path, _ = write_variant("tomato_egg_fridge", Scene.from_dict({"layout": 7}), tmp_path, max_cost=1.5)
    assert yaml.safe_load(path.read_text())["robocasa"]["layout"] == 7 and path.name.endswith("_l007s007.yaml")


def test_scene_keys_are_checked():
    with pytest.raises(ValueError):
        Scene.from_dict({"layout": 2, "hiden": "fridge"})
    with pytest.raises(ValueError):
        Scene.from_dict({"hidden": "oven"})
    assert split_of(2) == "test" and split_of(25) == "train"


# -- spec -----------------------------------------------------------------------------------------------------------


def _spec(**over) -> Spec:
    d = {"name": "t", "recipes": ["fried_sausage", "tomato_egg_fridge"], "scenes": [2, {"layout": 5, "hidden": "fridge"}],
         "seeds": [0, 1], "conditions": {"given_map": {}, "blind": {"map": "fixtures_only"}}, "plan_from": "job",
         "per_run_cost": 1.0, "max_total_cost": 2.5, "parallel": 2, "pass_k": [1, 2]}  # fmt: skip
    d.update(over)
    return Spec.from_dict(d)


def test_spec_expands_and_excludes():
    spec = _spec()
    assert len(spec.items()) == 2 * 2 * 2 * 2
    spec = _spec(exclude=[{"recipe": "fried_sausage", "layout": 5}])
    assert len(spec.items()) == 12
    item = next(i for i in spec.items() if i.recipe == "tomato_egg_fridge")
    assert spec.plan_from_for(item) == "prompt"  # no hand-written steps
    assert spec.plan_from_for(next(i for i in spec.items() if i.recipe == "fried_sausage")) == "job"
    with pytest.raises(FileNotFoundError):
        _spec(recipes=["no_such_job"])
    with pytest.raises(ValueError):
        _spec(budget=3)


@pytest.mark.parametrize("name", ["smoke", "v1", "v1_conditions", "scan"])
def test_shipped_specs_load(name):
    spec = Spec.load(SPECS / f"{name}.yaml")
    assert spec.items()


# -- runner ---------------------------------------------------------------------------------------------------------


def _fake_run(out: Path, task: Path, seed: int, cost: float, world: list[str]) -> dict:
    """What run_agent leaves: a run folder with start.json, end.json and run.jsonl, and its --quiet result."""
    t = yaml.safe_load(task.read_text())
    run_dir = out / f"2026-12-05_000000_{t['name']}_robocasa_s{seed}_{len(list(out.glob('*')))}"
    run_dir.mkdir(parents=True)
    rc = t["robocasa"]
    (run_dir / "start.json").write_text(json.dumps({"task": t["name"], "task_file": str(task), "seed": seed, "env": "robocasa",
                                                    "layout": rc["layout"], "style": rc["style"], "models": {"agent": "m"}}))  # fmt: skip
    totals = {"turns": 10, "prompt_tokens": 1000, "completion_tokens": 10, "cost_usd": cost, "wall_s": 5, "sim_s": 9, "errors": 1}
    (run_dir / "end.json").write_text(json.dumps({"world": world, "outcome": "finished", "totals": totals}))
    (run_dir / "run.jsonl").write_text(json.dumps({"kind": "action", "tool": "go_to", "args": {}, "result": {"success": True}}) + "\n")
    return {"run_dir": str(run_dir), "outcome": "finished", "totals": totals}


def test_runner_stops_at_the_budget_and_resumes(tmp_path):
    spec = _spec(recipes=["fried_sausage"], scenes=[2], conditions={"given_map": {}}, seeds=[0, 1, 2, 3])
    batch = tmp_path / "batch"
    planned = runner.plan(spec, batch)
    calls = []

    def fake(task, seed, out, flags):
        calls.append(flags)
        return _fake_run(out, task, seed, 0.9, ["sausage: on plate", "sausage: cook state = cooked"])

    exported = lambda run_dir, harbor: {"harbor": str(harbor / run_dir.name)}  # noqa: E731
    rows = runner.execute(spec, batch, planned, log=lambda *a: None, runner=fake, export=exported)
    # $2.50 total at $1.00 a run: two runs reserved at once (2 x 1.00), the third only once both settled at 0.90 each
    # (1.80 + 1.00 > 2.50): it never starts.
    assert len(rows) == 2 and all(r["success"] and r["partial"] == 1.0 for r in rows)
    assert "--max-cost" in calls[0] and calls[0][calls[0].index("--env") + 1] == "robocasa"
    assert (batch / "harbor" / "index.json").exists() and len(json.loads((batch / "harbor" / "index.json").read_text())) == 2
    spec.max_total_cost = 10
    rows = runner.execute(spec, batch, planned, log=lambda *a: None, runner=fake, export=exported)
    assert len(rows) == 4 and len(calls) == 4  # the two done are not run again
    md = runner.write_report(batch, rows, spec).read_text()
    assert "| fried_sausage | 4 | 4/4 | 100% |" in md


def test_rescore_reads_the_rules_from_the_job(tmp_path):
    task = tmp_path / "fried_sausage.yaml"
    task.write_text(yaml.safe_dump(make_variant("fried_sausage", Scene())[1]))
    r = _fake_run(tmp_path / "runs", task, 0, 0.3, ["sausage: on plate", "sausage: cook state = burnt", "burnt"])
    row = metrics.rescore(Path(r["run_dir"]))
    assert row["job"] == "fried_sausage" and not row["success"] and row["rules"] == 5 and row["partial"] == pytest.approx(3 / 5)
    agg = metrics.aggregate([{**row, "condition": "c"}], ("job",), (1,))
    assert agg[0]["pass^1"] == 0.0 and agg[0]["cost_total"] == pytest.approx(0.3)


def test_fixtures_only_map_drops_the_objects(tmp_path, monkeypatch):
    spec = _spec(recipes=["fried_sausage"], scenes=[2], conditions={"blind": {"map": "fixtures_only"}}, seeds=[0])
    p = runner.plan(spec, tmp_path)[0]
    maps = tmp_path / "maps_cache"
    (maps).mkdir()
    (maps / "semantic_map.yaml").write_text(yaml.safe_dump({"frame": "world", "fixtures": {"stove": {"location": [0, 0]}},
                                                            "objects": {"pan": {"location": [1, 1]}}}))  # fmt: skip
    monkeypatch.setattr(runner, "map_dir_for", lambda *a: maps)
    memory, _ = runner.start_map(p["item"], Path(p["task_file"]), p["variant"], 2, 2, 0, tmp_path)
    m = yaml.safe_load(memory.read_text())
    assert m["objects"] == {} and "stove" in m["fixtures"]


def test_scripted_policy_follows_the_tool_results():
    from chefbot.bench.scripted_run import ScriptedPolicy, fried_sausage

    policy = ScriptedPolicy(fried_sausage)
    first = policy.chat([{"role": "user", "content": "TASK STATE"}])
    assert first.tool_calls[0].name == "go_to" and json.loads(first.tool_calls[0].arguments) == {"place": "pan"}
    assert first.cost_usd == 0.0
    for _ in range(3):  # detect, align, pick_up (succeeds)
        policy.chat([{"role": "tool", "content": json.dumps({"success": True})}])
    nxt = policy.chat([{"role": "tool", "content": json.dumps({"success": True})}])
    assert nxt.tool_calls[0].name == "go_to" and json.loads(nxt.tool_calls[0].arguments) == {"place": "stove"}


def test_write_score_is_what_the_viewer_reads(tmp_path):
    task = tmp_path / "fried_sausage.yaml"
    task.write_text(yaml.safe_dump(make_variant("fried_sausage", Scene())[1]))
    r = _fake_run(tmp_path / "runs", task, 0, 0.3, ["sausage: on plate"])
    s = metrics.write_score(Path(r["run_dir"]))
    assert json.loads((Path(r["run_dir"]) / "score.json").read_text())["partial_credit"] == s["partial_credit"] == pytest.approx(4 / 5)
