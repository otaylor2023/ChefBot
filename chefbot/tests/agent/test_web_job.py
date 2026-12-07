"""scripts/web_job.py: a web recipe's run folder -> a ChefBot job for the symbolic kitchen (fake LLM, no network)."""

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from chefbot.environments.symbolic.scenario import Scenario
from chefbot.scripts.web_job import build_job, main, map_items

RECIPE = """Eggs in Purgatory

Ingredients
- Tomato passata, 250 gr
- Eggs, 4
- Garlic, 1 clove
- Salt, to taste

Instructions
1. Brown the garlic in a non-stick pan with oil.
2. Pour in the tomato passata and cook for about 10 minutes.
3. Crack the eggs into the pan and cook for 5-6 minutes, until the white has set.
"""

SBATTUTO = """Uovo sbattuto

Ingredients
- Eggs, 2
- Sugar, 4 tablespoons
- Cream, a splash

Instructions
1. Crack the eggs into a bowl.
2. Add the sugar and beat with a whisk until pale and frothy.
3. Serve right away.
"""

REPLY = json.dumps({"dish": "eggs in purgatory", "items": [
    {"recipe": "Tomato passata", "kind": "tomato", "role": "food", "why": "same part"},
    {"recipe": "Eggs", "kind": "egg", "role": "food", "why": "one egg"},
    {"recipe": "Garlic", "kind": None, "role": "food", "why": "not here"},
    {"recipe": "Salt", "kind": "seasoning", "role": "food", "why": "made up"},
    {"recipe": "non-stick pan", "kind": "pan", "role": "cookware", "why": "a pan"},
]})


class FakeLLM:
    model = "fake"

    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, messages, temperature=None):
        self.calls.append(messages)
        return SimpleNamespace(text="```json\n" + self.text + "\n```", cost_usd=0.002)


def test_code_refuses_a_kind_the_kitchen_does_not_have():
    items, record = map_items(RECIPE, FakeLLM(REPLY))
    kinds = {i["recipe"]: i["kind"] for i in items}
    assert kinds == {"Tomato passata": "tomato", "Eggs": "egg", "Garlic": None, "Salt": None, "non-stick pan": "pan"}
    assert record["refused"][0]["problem"] == "'seasoning' is not a kind this kitchen has"
    assert record["messages"][1]["content"] == RECIPE and record["cost_usd"] == 0.002


def test_the_job_has_the_kitchen_the_request_and_a_success_check():
    items, _ = map_items(RECIPE, FakeLLM(REPLY))
    steps = [{"id": "s1", "goal": "Brown the garlic", "hint": "ROBOT PARTIAL"},
             {"id": "s2", "goal": "Adjust the salt", "depends_on": ["s1"], "hint": "ROBOT UNSUPPORTED: no shaker"}]
    job = build_job("web_eggs_in_purgatory", RECIPE, steps, items, "https://example/uova")
    objs = {o["name"]: o for o in job["symbolic"]["objects"]}
    assert objs["egg"] == {"name": "egg", "in": "fridge"} and objs["tomato"] == {"name": "tomato", "on": "counter_2"}
    assert objs["pan"]["on"] == "counter_2" and objs["plate"]["on"] == "counter_1"
    assert job["symbolic"]["success"]["require"] == [r"(cracked_)?egg(_\d+)?: on plate", "tomato: on plate",
                                                     r"(cracked_)?egg(_\d+)?: cook state = set", "tomato: cook state = cooked"]
    assert "burnt" in job["symbolic"]["success"]["forbid"] and "steps" not in job        # the planner plans it
    p = job["prompt"]
    assert "Tomato passata -> tomato" in p and "Left out (not in this kitchen; skip those steps): Garlic, Salt" in p
    assert "s2. Adjust the salt  [after s1]  [needs a person: skip it]" in p and "Pour in the tomato passata" in p
    assert job["source"] == {"url": "https://example/uova", "swapped": ["Tomato passata -> tomato", "Eggs -> egg",
                             "non-stick pan -> pan"], "left_out": ["Garlic", "Salt"]}


def test_the_written_job_loads_as_a_symbolic_scenario(tmp_path, monkeypatch):
    run = tmp_path / "find_run"
    run.mkdir()
    (run / "recipe.txt").write_text(RECIPE)
    (run / "recipe.meta.json").write_text(json.dumps({"dish": "uova in purgatorio", "url": "https://example/uova"}))
    monkeypatch.setattr("chefbot.agent.loop.llm.OpenRouterClient", lambda model: FakeLLM(REPLY))
    out = tmp_path / "web_uova.yaml"
    assert main([str(run), "--out", str(out)]) == 0
    job = yaml.safe_load(out.read_text())
    assert job["name"] == "web_uova_in_purgatorio" and (run / "kitchen_map.json").exists()
    world = Scenario.load(out).world   # the symbolic kitchen builds from it
    assert {"egg", "tomato", "pan", "plate"} <= set(world.things)
    assert world.things["egg"].where == ("in", "fridge")


def test_cooking_water_is_not_served_and_cracking_brings_its_tools(tmp_path):
    # 2026-11-20: patate in padella failed on "water: on plate"; uova strapazzate was refused for no bowl or cracker
    reply = json.dumps({"dish": "x", "items": [
        {"recipe": "potatoes", "kind": "potato", "served": True}, {"recipe": "water", "kind": "water", "served": False},
        {"recipe": "eggs", "kind": "egg", "served": True}, {"recipe": "(to crack the eggs)", "kind": "egg cracker"},
        {"recipe": "(to beat the eggs)", "kind": "whisk"}, {"recipe": "pot", "kind": "pot"}]})
    items, record = map_items(RECIPE, FakeLLM(reply))
    assert [r["recipe"] for r in record["refused"]] == ["water"]     # a loose liquid: this kitchen can't hold one
    job = build_job("x", RECIPE, [], items, None)
    req = job["symbolic"]["success"]["require"]
    assert not any(r.startswith("water") for r in req) and "potato: on plate" in req
    objs = {o["name"]: o for o in job["symbolic"]["objects"]}
    assert objs["egg_cracker"] == {"name": "egg_cracker", "kind": "egg cracker", "on": "counter_1"}
    assert "whisk" in objs and objs["bowl"]["on"] == "counter_1" and "water" not in objs
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(job))
    assert {"potato", "egg", "egg_cracker", "whisk", "bowl", "pot"} <= set(Scenario.load(tmp_path / "x.yaml").world.things)


def test_a_recipe_with_no_pan_or_pot_is_a_raw_dish_served_in_the_bowl(tmp_path):
    # 2026-11-20: l'uovo sbattuto della nonna (egg whisked with sugar, no heat) was scored as cooked and on the plate
    reply = json.dumps({"dish": "uovo sbattuto", "items": [
        {"recipe": "eggs", "kind": "egg"}, {"recipe": "sugar", "kind": None}, {"recipe": "cream", "kind": "milk"},
        {"recipe": "(to crack the eggs)", "kind": "egg cracker"}, {"recipe": "(to beat the eggs)", "kind": "whisk"}]})
    items, record = map_items(SBATTUTO, FakeLLM(reply))
    assert [r["recipe"] for r in record["refused"]] == ["cream"]               # a loose liquid: not in this kitchen
    job = build_job("x", SBATTUTO, [], items, None)
    egg = r"(cracked_)?egg(_\d+)?"
    assert job["symbolic"]["success"]["require"] == [f"{egg}: inside bowl", f"{egg}: beaten"]
    assert f"{egg}: cook state = (?!raw)" in job["symbolic"]["success"]["forbid"]
    names = {o["name"] for o in job["symbolic"]["objects"]}
    assert names == {"egg", "egg_cracker", "whisk", "bowl"}                    # no pan, no plate
    assert "Serve it in the bowl. Nothing here is cooked" in job["prompt"] and "on the plate" not in job["prompt"]
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(job))
    assert names <= set(Scenario.load(tmp_path / "x.yaml").world.things)


def test_a_job_gets_a_robocasa_section_only_when_robocasa_has_every_object():
    items, _ = map_items(RECIPE, FakeLLM(REPLY))               # tomato, egg, pan (+ plate): all have RoboCasa models
    job = build_job("x", RECIPE, [], items, None)
    assert {o["category"] for o in job["robocasa"]["objects"]} == {"tomato", "egg", "pan", "plate"}
    assert job["robocasa"]["success"] == job["symbolic"]["success"]
    cracker = json.dumps({"dish": "x", "items": [{"recipe": "eggs", "kind": "egg"}, {"recipe": "c", "kind": "egg cracker"}]})
    items, _ = map_items(RECIPE, FakeLLM(cracker))
    job = build_job("x", RECIPE, [], items, None)
    from chefbot.scripts.web_job import ROBOCASA_WITHOUT

    if "egg_cracker" in ROBOCASA_WITHOUT:  # chefbot: RoboCasa's robot cracks the egg it holds (crack), no cracker
        assert [o["category"] for o in job["robocasa"]["objects"]] == ["egg", "bowl"]
    else:  # jack: no egg cracker model in RoboCasa
        assert "robocasa" not in job


def test_every_codemap_boundary_is_a_function_in_the_repo():
    # a renamed function would silently merge its steps into the one before it on the trace page's code tree
    import ast
    from chefbot.scripts.codemap import BOUNDARIES, REPO
    for file, qualname in BOUNDARIES:
        tree = ast.parse((Path(REPO) / file).read_text())
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        names |= {f"{c.name}.{n.name}" for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body
                  if isinstance(n, ast.FunctionDef)}
        assert qualname in names, f"{file}: no {qualname}"
