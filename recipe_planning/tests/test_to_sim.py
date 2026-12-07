"""Simulator binding (recipe_ir/to_sim.py): offline, against the recorded extractions in sim_integration/recipes/.
The simulator run itself is in sim_integration/run_sim.py (ChefBot venv); its result file is checked when present."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from recipe_ir.to_sim import bind, kind_of_food, load_constraints

SI = Path(__file__).resolve().parents[1] / "sim_integration"
C = load_constraints()
ADAPT = yaml.safe_load((SI / "adaptations.yaml").read_text())


def _load(rid):
    return json.loads((SI / "recipes" / rid / "actions.json").read_text())


def _scene(name):
    return yaml.safe_load((SI / "scenes" / f"{name}.yaml").read_text())


def _drop(sc, name):
    sc = copy.deepcopy(sc)
    sc["objects"] = [o for o in sc["objects"] if o["name"] != name]
    return sc


def test_constraints_are_generated_from_the_simulator():
    assert C["generated_by"] == "sim_integration/dump_constraints.py" and C["source"]["commit"]
    assert "egg" in C["food_kinds"] and "olive oil" not in C["food_kinds"]


@pytest.mark.parametrize("name,kind", [("large eggs", "egg"), ("milk", "milk"), ("yellow onion", "onion"),
                                       ("peanut butter", None), ("plant milk", None), ("olive oil", None),
                                       ("green onion", None), ("sweet potato", None)])
def test_food_names_bind_only_when_they_are_the_sim_kind(name, kind):
    assert kind_of_food(name, C["food_kinds"]) == kind


@pytest.mark.parametrize("rid", ["R1_scrambled_eggs", "R2_zaatar_fried_eggs"])
def test_published_recipe_blocks_and_only_the_named_adaptation_binds(rid):
    sc = _scene("scrambled_eggs" if rid.startswith("R1") else "fried_egg")
    pub = bind(_load(rid), sc)
    assert not pub["executable"] and pub["variant"] == "published" and pub["job"] is None
    ad = bind(_load(rid), sc, ADAPT[rid])
    assert ad["executable"] and ad["variant"] == "adapted" and ad["adaptations"]
    assert ad["job"]["source"]["variant"] == "adapted" and ad["job"]["symbolic"]["success"]["require"]


def test_unadapted_omission_is_not_silent():
    """Omitting a STEP without omitting the ingredient it used blocks: nothing is dropped quietly."""
    ad = copy.deepcopy(ADAPT["R1_scrambled_eggs"])
    ad["omit_ingredients"] = [x for x in ad["omit_ingredients"] if x["id"] != "olive_oil"]
    rep = bind(_load("R1_scrambled_eggs"), _scene("scrambled_eggs"), ad)
    assert not rep["executable"] and any(b["subject"] == "extra-virgin olive oil" for b in rep["blockers"])


@pytest.mark.parametrize("change,kind", [("milk", "missing_ingredient"), ("egg_3", "insufficient_quantity"),
                                         ("egg_cracker", "missing_equipment")])
def test_negative_scenes_block_before_execution(change, kind):
    rep = bind(_load("R1_scrambled_eggs"), _drop(_scene("scrambled_eggs"), change), ADAPT["R1_scrambled_eggs"])
    assert not rep["executable"] and rep["script"] is None and rep["blockers"][0]["kind"] == kind


def test_unsupported_operation_blocks():
    ad = copy.deepcopy(ADAPT["R1_scrambled_eggs"])
    ad["omit_steps"] = [x for x in ad["omit_steps"] if x["id"] != "s11"]
    ad["omit_ingredients"] = [x for x in ad["omit_ingredients"] if x["id"] not in ("sea_salt", "black_pepper")]
    rep = bind(_load("R1_scrambled_eggs"), _scene("scrambled_eggs"), ad)
    assert any(b["kind"] == "unsupported_operation" and "season" in b["subject"] for b in rep["blockers"])


def test_a_full_fixture_blocks_the_scene():
    sc = _scene("scrambled_eggs")
    sc["objects"].append({"name": "egg_4", "kind": "egg", "in": "fridge"})   # the fridge has 3 slots
    rep = bind(_load("R1_scrambled_eggs"), sc, ADAPT["R1_scrambled_eggs"])
    assert any(b["kind"] == "scene" and b["subject"] == "fridge" for b in rep["blockers"])


def test_boiling_an_egg_is_blocked_by_the_sims_cook_model():
    rep = bind(_load("R3_soft_boiled_eggs"), _scene("full_pantry"))
    assert any("no boiling model" in b["why"] for b in rep["blockers"])


def test_recorded_simulator_results_reach_the_expected_final_state():
    p = SI / "sim_results.json"
    if not p.exists():
        pytest.skip("run sim_integration/run_sim.py --all in the ChefBot environment first")
    res = {(r["recipe"], r["tag"]): r for r in json.loads(p.read_text())}
    for key in [("R1_scrambled_eggs", "adapted"), ("R2_zaatar_fried_eggs", "adapted")]:
        assert res[key]["ran"] and res[key]["reached_expected_final_state"] and not res[key]["failed_calls"]
    assert all(not r["ran"] for k, r in res.items() if k[1] in ("published", "case"))
