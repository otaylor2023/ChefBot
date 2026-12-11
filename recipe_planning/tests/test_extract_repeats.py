"""Repeat-extraction comparison on synthetic IR (no model)."""
from recipe_agent.contracts import Quantity, RecipeCandidate
from recipe_agent.extract_repeats import compare


def cand(qty="2 cups", fraction=1.0, edges=(("s1", "s2"),), unknowns=(), extra_ing=False):
    ings = [{"id": "i1", "name": "blueberries", "quantity_raw": qty, "optional": False},
            {"id": "i2", "name": "flour", "quantity_raw": "1 cup", "optional": False}]
    if extra_ing:
        ings.append({"id": "i3", "name": "salt", "quantity_raw": None, "optional": True})
    ir = {"ingredients": ings, "ambiguities": [],
          "steps": [{"id": "s1", "verb": "mix", "inputs": [{"ref": "i1", "fraction": fraction}, {"ref": "i2", "fraction": 1.0}]},
                    {"id": "s2", "verb": "bake", "inputs": [{"ref": "s1_out", "fraction": None}]}]}
    return RecipeCandidate(id="r", url="u", title="t", fetched_at="", content_hash="", source_kind="json-ld",
                           servings=None, ingredients=[], equipment=[], steps=[], ir=ir, ir_status="ok",
                           edges=list(edges), unknowns=list(unknowns))


def test_identical_runs():
    r = compare([cand(), cand(), cand()], {"home_cook": ["eligible"] * 3})
    assert all(r[k]["identical"] for k in ("ingredients", "quantities", "dependencies", "unknowns", "operations"))
    assert r["eligibility"]["home_cook"]["identical"]


def test_changes_are_reported_per_dimension():
    r = compare([cand(), cand(qty="1 cup", fraction=0.5), cand(edges=(), unknowns=("ir:amount: vague",), extra_ing=True)],
                {"home_cook": ["eligible", "eligible", "needs_clarification"]})
    assert not r["quantities"]["identical"] and r["quantities"]["mean_jaccard"] < 1
    assert not r["dependencies"]["identical"] and not r["unknowns"]["identical"]
    assert not r["ingredients"]["identical"] and not r["eligibility"]["home_cook"]["identical"]
    assert r["operations"]["identical"]                        # same verbs each time


def test_missing_ir_counted():
    bad = cand()
    bad.ir = None
    assert compare([cand(), bad])["ir_valid"] == 1
