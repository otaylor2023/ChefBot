"""recipe_ir.to_robocasa in ABSTRACT mode (skills/chefbot_robocasa_abstract.yaml): pantry items kept as measured
abstract additions, cuts kept as abstract cuts, finite pantry, and the physical profile unchanged."""
import copy

from recipe_ir.to_robocasa import SKILLS, convert, load_profile
from test_to_robocasa import FRIED, handoff, ops_of

ABS = load_profile(SKILLS / "chefbot_robocasa_abstract.yaml")
PHYS = load_profile()

ONIONS = handoff("Caramelized Onions",
                 [("3 medium onions", "onion", 3, "count", False), ("1 Tbsp olive oil", "olive oil", 14.787, "ml", False),
                  ("1 Tbsp butter", "butter", 14.787, "ml", False), ("½ tsp salt", "salt", 2.464, "ml", False)],
                 ["Peel and slice onions into even strips.", "Melt butter and olive oil in pan over medium high heat.",
                  "Add onions and stir to evenly coat with oil.", "Season onions with salt to help release water.",
                  "Allow onions to cook at medium high heat for 5-10 minutes.",
                  "When onions are a deep golden brown, they are done!"],
                 equipment=["stovetop", "skillet"])
ONIONS["recipe"]["servings"] = 16.0


def test_the_physical_profile_still_omits_and_the_abstract_one_keeps_the_recipe():
    phys = convert(FRIED, PHYS, ops_of)
    assert [m["how"] for m in phys["mapping"]] == ["omitted", "exact", "omitted", "omitted"]
    assert phys["job"]["name"] == "ui_za_atar_fried_eggs" and "abstract" not in phys["job"]["robocasa"]
    ab = convert(FRIED, ABS, ops_of)
    assert ab["adapted"]["compatible"] is False                          # za'atar is not in the pantry: a blocker,
    assert any("za'atar" in b["subject"] and "not in the abstract pantry" in b["why"] for b in ab["adapted"]["blockers"])
    assert [m["how"] for m in ab["mapping"]] == ["abstract", "exact", "blocked", "abstract"]   # never an omission


def test_caramelized_onions_cut_and_measured_adds_scaled_to_one_onion():
    c = convert(ONIONS, ABS, ops_of)
    assert c["adapted"]["compatible"], c["adapted"]["blockers"]
    ab = c["abstract"]
    assert ab["cut"] == [{"food": "onion", "style": "slice"}]
    by = {a["item"]: a for a in ab["add"]}
    assert by["olive oil"]["amount"] == round(14.787 / 3, 2) and by["olive oil"]["cooked"]      # 3 onions -> 1
    assert by["butter"]["cooked"] and by["salt"]["cooked"] and by["salt"]["amount"] == round(2.464 / 3, 2)
    assert any(a["kind"] == "portion" and "3 onion -> 1 onion" in a["change"] for a in c["adapted"]["adaptations"])
    st = {s["id"]: s for s in c["steps"]}
    assert st["s6"]["status"] in ("note", "kept")                          # a doneness cue: never a blocker
    assert st["s2"]["status"] == "abstract" and "added" in st["s2"]["note"].lower()   # melt the fat = add it
    job = c["job"]
    assert job["library"] == "chefbot_abstract" and job["name"].startswith("ui_abs_")
    rq = job["robocasa"]["success"]["require"]
    assert r"dish needs olive oil 4.93 ml cooked in: met" in rq and r"dish needs onion cut \(slice\): met" in rq
    assert "onion: on plate" in rq and "onion: cook state = cooked" in rq
    pantry = job["robocasa"]["abstract"]["pantry"]
    assert pantry["olive oil"] == {"amount": 30, "unit": "ml"}             # the whole finite pantry, as stocked
    assert "PANTRY (finite" in job["prompt"] and "ABSTRACT" in job["prompt"]


def test_missing_and_insufficient_pantry_items_block():
    prof = copy.deepcopy(ABS)
    del prof["abstract"]["pantry"]["butter"]
    prof["abstract"]["pantry"]["olive oil"]["amount"] = 2                   # 2 ml in stock, 4.93 needed
    c = convert(ONIONS, prof, ops_of)
    why = " | ".join(b["why"] for b in c["adapted"]["blockers"])
    assert not c["adapted"]["compatible"] and c["job"] is None
    assert "'butter' has no RoboCasa model and is not in the abstract pantry" in why
    assert "insufficient in the pantry: needs 4.93 ml of olive oil, it has 2 ml" in why


def test_an_unrecognised_action_still_blocks():
    h = copy.deepcopy(ONIONS)
    h["steps"].append({"id": "s7", "text": "Wrap the onions tightly in foil.", "operations": ["other"], "depends_on": []})
    c = convert(h, ABS, ops_of)
    assert any(b["subject"].startswith("s7") and "unrecognised action" in b["why"] for b in c["adapted"]["blockers"])


def test_an_ingredient_line_repeated_as_a_step_is_a_note():
    h = copy.deepcopy(ONIONS)
    h["steps"].append({"id": "s7", "text": "3 medium onions", "operations": ["other"], "depends_on": []})
    c = convert(h, ABS, ops_of)
    assert c["adapted"]["compatible"] and {s["id"]: s for s in c["steps"]}["s7"]["status"] == "note"
