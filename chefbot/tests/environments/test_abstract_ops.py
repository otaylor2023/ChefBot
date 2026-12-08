"""Abstract cut and measured add (environments/abstract_ops.py): preconditions, inventory, contents, and a final
check that reads the dish's state, not which tools were called."""
import pytest

from chefbot.environments.abstract_ops import AbstractError, AbstractKitchen, View
from chefbot.environments.success import check_success

LABELS = {"tomato": "tomato", "onion": "onion", "pan": "pan", "bowl": "bowl", "plate": "plate", "burner_1": "burner",
          "counter_1": "counter", "fridge": "fridge"}
FOODS = {"tomato": "tomato", "onion": "onion"}


def view(where=None, stage=None, heating=(), stirring=None, covered=()):
    w = {"tomato": ("on", "counter_1"), "onion": ("on", "counter_1"), "pan": ("on", "counter_1"),
         "bowl": ("on", "counter_1"), "plate": ("on", "counter_1"), **(where or {})}
    return View(FOODS, w, stage or {}, set(heating), stirring, set(covered), LABELS)


def kitchen(**req):
    return AbstractKitchen({"pantry": {"olive oil": {"amount": 30, "unit": "ml"}, "salt": {"amount": 5, "unit": "g"},
                                       "garlic": {"amount": 2, "unit": "count", "form": "minced"}},
                            "require": req})


# -- cut ----------------------------------------------------------------------------------------------------
def test_cut_changes_the_preparation_state_of_that_food_only():
    k = kitchen()
    assert "ABSTRACT" in k.cut("tomato", "dice", view())
    assert k.cut_state == {"tomato": "dice"}
    assert "tomato: cut (dice, abstract)" in k.facts(view())
    assert not any(l.startswith("onion: cut") for l in k.facts(view()))


@pytest.mark.parametrize("target,v,code", [
    ("pan", view(), "not_food"),                                             # not an ingredient
    ("basil", view(), "not_food"),                                           # not in this kitchen
    ("tomato", view({"tomato": ("held", "")}), "held"),
    ("tomato", view({"tomato": ("inside", "pan")}, heating={"pan"}), "heating"),
    ("tomato", view(stage={"tomato": "cooked"}), "cooked"),                  # cut after cooking: wrong order
])
def test_cut_refuses(target, v, code):
    with pytest.raises(AbstractError) as e:
        kitchen().cut(target, "dice", v)
    assert e.value.code == code


def test_cut_twice_and_bad_style_refused():
    k = kitchen()
    k.cut("onion", "slice", view())
    with pytest.raises(AbstractError, match="already cut"):
        k.cut("onion", "dice", view())
    with pytest.raises(AbstractError) as e:
        k.cut("tomato", "spiralize", view())
    assert e.value.code == "invalid_arguments"


# -- add ----------------------------------------------------------------------------------------------------
def test_add_checks_quantity_decrements_the_pantry_and_fills_the_destination():
    k = kitchen()
    k.add("olive oil", 1, "tbsp", "pan", view())
    assert k.pantry["olive oil"].amount == pytest.approx(30 - 14.787)
    assert k.contents["pan"]["olive oil"] == pytest.approx(14.787)
    assert "pantry: olive oil 15.21 ml left of 30 (abstract)" in k.facts(view())
    assert any(l.startswith("pan: contains olive oil (14.79 ml") for l in k.facts(view()))
    with pytest.raises(AbstractError) as e:                                  # 15.2 ml left: 2 tbsp is too much
        k.add("olive oil", 2, "tbsp", "pan", view())
    assert e.value.code == "insufficient_quantity" and k.pantry["olive oil"].amount == pytest.approx(15.213)
    k.add("salt", 2, "pinch", "pan", view())
    assert k.pantry["salt"].amount == pytest.approx(5 - 0.7)


@pytest.mark.parametrize("item,amount,unit,into,v,code", [
    ("butter", 1, "tbsp", "pan", view(), "missing_ingredient"),            # not in the pantry
    ("garlic", 3, "clove", "pan", view(), "insufficient_quantity"),        # 2 cloves in stock
    ("olive oil", 1, "tbsp", "fridge", view(), "invalid_destination"),
    ("olive oil", 1, "tbsp", "tomato", view(), "invalid_destination"),     # into a food, not a container
    ("olive oil", 1, "tbsp", "pan", view({"pan": ("held", "")}), "invalid_destination"),
    ("olive oil", 1, "tbsp", "pan", view(covered={"pan"}), "invalid_destination"),
    ("olive oil", 5, "g", "pan", view(), "invalid_arguments"),             # a liquid measured in ml
    ("garlic", 1, "pinch", "pan", view(), "invalid_arguments"),            # counted: no pinch
    ("olive oil", 0, "ml", "pan", view(), "invalid_arguments"),
])
def test_add_refuses_and_changes_nothing(item, amount, unit, into, v, code):
    k = kitchen()
    before = {n: i.amount for n, i in k.pantry.items()}
    with pytest.raises(AbstractError) as e:
        k.add(item, amount, unit, into, v)
    assert e.value.code == code
    assert {n: i.amount for n, i in k.pantry.items()} == before and k.contents == {}


# -- mixing into the food, and the final check -------------------------------------------------------------
def test_added_item_is_cooked_in_only_when_heated_with_the_food():
    k = kitchen()
    k.add("garlic", 2, "clove", "pan", view())
    k.update(view())                                                         # pan on the counter, empty: stays
    assert k.contents["pan"] == {"garlic": 2}
    hot = view({"tomato": ("inside", "pan")}, heating={"pan"})
    k.update(hot)
    assert k.contents["pan"] == {} and k.mixed["tomato"]["garlic"] == {"amount": 2, "cooked": True}
    assert "tomato: with garlic (2 count, cooked in, abstract)" in k.facts(hot)


def test_raw_salad_mixes_in_a_bowl_only_when_stirred():
    k = kitchen()
    k.add("olive oil", 10, "ml", "bowl", view())
    in_bowl = view({"tomato": ("inside", "bowl")})
    k.update(in_bowl)
    assert "tomato" not in k.mixed                                           # not stirred yet
    k.update(view({"tomato": ("inside", "bowl")}, stirring="bowl"))
    assert k.mixed["tomato"]["olive oil"] == {"amount": 10, "cooked": False}


RULES = {"require": [r"tomato: on plate", r"tomato: cut \(dice", r"dish needs olive oil 15 ml cooked in: met",
                     r"dish needs tomato cut \(dice\): met"]}


def _served(k):
    plated = view({"tomato": ("on", "plate")})
    return [f"tomato: on plate", *k.facts(plated)]


def test_final_check_passes_on_the_dish_state():
    k = kitchen(add=[{"item": "olive oil", "amount": 15, "unit": "ml", "cooked": True}], cut=[{"food": "tomato", "style": "dice"}])
    k.cut("tomato", "dice", view())
    k.add("olive oil", 15, "ml", "pan", view())
    k.update(view({"tomato": ("inside", "pan")}, heating={"pan"}))
    assert check_success(RULES, _served(k))["success"]


def test_final_check_fails_when_the_tools_ran_but_the_dish_lacks_it():
    """Every tool returned success; the oil never met the tomato (added to the pan after the tomato left it)."""
    k = kitchen(add=[{"item": "olive oil", "amount": 15, "unit": "ml", "cooked": True}], cut=[{"food": "tomato", "style": "dice"}])
    k.cut("tomato", "dice", view())
    k.update(view({"tomato": ("inside", "pan")}, heating={"pan"}))           # cooked without the oil
    k.add("olive oil", 15, "ml", "pan", view())                              # added afterwards: stays in the pan
    r = check_success(RULES, _served(k), tools_called=["cut", "add_ingredient"])
    assert not r["success"] and "dish needs olive oil 15 ml cooked in: met" in r["missing"]
    assert "dish needs olive oil 15 ml cooked in: missing" in _served(k)


def test_final_check_fails_on_a_short_amount_and_on_raw_where_cooked_is_required():
    k = kitchen(add=[{"item": "olive oil", "amount": 15, "unit": "ml", "cooked": True}])
    k.add("olive oil", 5, "ml", "pan", view())
    k.update(view({"tomato": ("inside", "pan")}, heating={"pan"}))
    assert "dish needs olive oil 15 ml cooked in: short (5 ml in the served food)" in _served(k)
    k2 = kitchen(add=[{"item": "olive oil", "amount": 15, "unit": "ml", "cooked": True}])
    k2.add("olive oil", 15, "ml", "plate", view())
    k2.update(view({"tomato": ("on", "plate")}))                             # on the plate, never heated
    assert "dish needs olive oil 15 ml cooked in: missing" in _served(k2)


def test_pantry_is_explicit_and_finite():
    with pytest.raises(ValueError):
        AbstractKitchen({"pantry": {"salt": {"amount": -1, "unit": "g"}}})
    with pytest.raises(ValueError):
        AbstractKitchen({"pantry": {"salt": {"amount": 1, "unit": "pinch"}}})
    assert AbstractKitchen({}).pantry == {}                                  # no pantry listed: nothing to add


def test_the_cut_tool_offers_every_style_the_kitchen_checks():
    """The agent can only pick a style the tool names: a style missing from the description is one it can't ask for
    (8 Dec: "cut into wedges" became "quarter" and the final check failed)."""
    import re
    from pathlib import Path
    import yaml
    from chefbot.environments.abstract_ops import CUT_STYLES
    sk = yaml.safe_load((Path(__file__).resolve().parents[2] / "skills/cut/robotapi_v1/skill.yaml").read_text())
    text = yaml.safe_dump(sk)
    assert all(re.search(rf"\b{s}\b", text) for s in CUT_STYLES), [s for s in CUT_STYLES if not re.search(rf"\b{s}\b", text)]
