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
    assert pantry["olive oil"] == {"amount": 45, "unit": "ml"}             # the whole finite pantry, as stocked (revision 2)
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


SALAD = handoff("Tomato Salad",
                [("1 tomato (cut into wedges)", "tomato", 1, "count", False), ("1 tablespoon olive oil", "olive oil", 14.787, "ml", False),
                 ("¼ cup Gremolata (plus more if desired)", "gremolata", 59.15, "ml", True),
                 ("Fresh basil leaves", "basil", None, None, False)],
                ["Peel the tomato", "Cut the tomato into wedges", "combine the tomato and olive oil", "Arrange on a plate",
                 "sprinkle with the gremolata", "top with fresh basil"])
SALAD["recipe"]["servings"] = 4.0
SALAD["steps"][0]["operations"] = ["other"]       # as the Recipe IR tags them (the cue words call "peel" a cut style)
SALAD["steps"][3]["operations"] = ["transfer"]


def test_salad_keeps_garnishes_as_abstract_adds_and_the_stated_gremolata():
    c = convert(SALAD, ABS, ops_of)
    assert c["adapted"]["compatible"], c["adapted"]["blockers"]
    by = {a["item"]: a for a in c["abstract"]["add"]}
    assert by["gremolata"]["amount"] == round(59.15 / 4, 2)              # "(plus more if desired)": only the extra is optional
    assert any(x["kind"] == "required" and "gremolata" in x["change"] for x in c["adapted"]["adaptations"])
    assert "basil" in by and not by["basil"]["cooked"]
    st = {s["text"]: s for s in c["steps"]}
    assert st["sprinkle with the gremolata"]["status"] == "abstract"      # not omitted: the recipe keeps its garnish
    assert st["top with fresh basil"]["status"] == "abstract"
    assert c["abstract"]["cut"] == [{"food": "tomato", "style": "wedge"}]
    assert not any(x["kind"] == "step_omitted" for x in c["adapted"]["adaptations"])


def test_peel_is_a_labelled_preparation_assumption_not_a_silent_pass():
    c = convert(SALAD, ABS, ops_of)
    st = {s["text"]: s for s in c["steps"]}
    assert st["Peel the tomato"]["status"] == "adapted"
    assert any(x["kind"] == "prep_assumption" and "peel" in x["change"] for x in c["adapted"]["adaptations"])
    odd = copy.deepcopy(SALAD)                                              # peeling something that isn't here still blocks
    odd["steps"][0]["text"] = "Peel and pit the mango"
    odd["steps"][0]["operations"] = ["other"]
    assert any("mango" in b["subject"] for b in convert(odd, ABS, ops_of)["adapted"]["blockers"])


def test_a_pinch_of_salt_added_by_hand_is_abstract_not_a_robot_move():
    h = copy.deepcopy(ONIONS)
    h["steps"].insert(3, {"id": "s3b", "text": "add a pinch of salt", "operations": ["transfer"], "depends_on": []})
    st = {s["id"]: s for s in convert(h, ABS, ops_of)["steps"]}
    assert st["s3b"]["status"] == "abstract"


def test_an_optional_item_left_out_is_labelled():
    h = copy.deepcopy(SALAD)
    h["requirements"]["ingredients"][3]["optional"] = True
    h["requirements"]["ingredients"][3]["source_line"] = "Fresh basil leaves, optional"
    c = convert(h, ABS, ops_of)
    assert "basil" not in {a["item"] for a in c["abstract"]["add"]}
    assert any(x["kind"] == "omitted" and "basil" in x["subject"].lower() for x in c["adapted"]["adaptations"])


# -- the team's Shrimp Pasta al Pomodoro (catalog_supplied/): no modelled food, two burners, served in the pan --------
import json  # noqa: E402
from pathlib import Path  # noqa: E402

_SUPPLIED = json.loads((Path(__file__).parents[1] / "catalog_supplied" / "shrimp_pasta_al_pomodoro.json").read_text())
_LINES = _SUPPLIED["jsonld"]["recipeIngredient"]
SHRIMP_PASTA = handoff(
    "Shrimp Pasta al Pomodoro",
    [(_LINES[0], "rigatoni", 250, "g", False), (_LINES[1], "salt", 14.787, "ml", False),
     (_LINES[2], "olive oil", 44.36, "ml", False), (_LINES[3], "garlic", 3, "clove", False),
     (_LINES[4], "chili flake", 1.232, "ml", True), (_LINES[5], "tomato", 400, "g", False),
     (_LINES[6], "salt", 2.464, "ml", False), (_LINES[7], "shrimp", 250, "g", False),
     (_LINES[8], "basil leaf", 6, "count", False), (_LINES[9], "parmesan", 30, "g", False)],
    [s["text"] for s in _SUPPLIED["jsonld"]["recipeInstructions"]], equipment=["stovetop", "pot", "sieve", "sauté pan"])
SHRIMP_PASTA["recipe"]["servings"] = 3.0


def test_shrimp_pasta_keeps_the_whole_recipe_abstract_and_served_in_the_pan():
    c = convert(SHRIMP_PASTA, ABS, ops_of)
    assert c["adapted"]["compatible"], c["adapted"]["blockers"]
    ab = c["abstract"]
    amounts = {a["item"]: a["amount"] for a in ab["add"]}
    assert amounts == {"pasta": 250, "olive oil": 44.36, "garlic": 3, "crushed red pepper": 1.23, "crushed tomatoes": 400,
                       "salt": 2.46, "shrimp": 250, "basil leaves": 6, "parmesan": 30}   # no portion scaling
    assert "salt" in amounts and amounts["salt"] == 2.46          # the pasta water's salt is a start state, not an add
    assert {r["item"]: (r["stage"], r.get("drained", False)) for r in ab["stage"]} == {
        "pasta": ("cooked", True), "garlic": ("fragrant", False), "crushed tomatoes": ("simmered", False),
        "shrimp": ("cooked", False)}
    assert ab["serve_in"] == "pan" and ab["combine"] == {"stir_s": 60} and "water" in ab["start"]["saucepan"]
    kinds = [(a["kind"], a["change"]) for a in c["adapted"]["adaptations"]]
    assert ("portion", "the whole recipe as written (3 servings): no amount scaled") in kinds
    assert any(k == "tool" and "drain()" in ch for k, ch in kinds)            # the sieve: abstract drain
    assert any(k == "serve" for k, _ in kinds) and not any(k == "quantity" for k, _ in kinds)   # no "-> one tomato"
    job = c["job"]["robocasa"]
    assert [o["category"] for o in job["objects"]] == ["pan", "saucepan", "wooden_spoon"]      # no plate, no bowl
    assert "burner_\\w+: on" in job["success"]["forbid"] and "overcooked" in job["success"]["forbid"]
    steps = {s["id"]: s for s in c["steps"]}
    assert "drain" in steps["s6"]["operations"] and steps["s6"]["status"] == "abstract"   # "Lift the sieve out, ..."
    assert "turn_off" in steps["s7"]["operations"]                         # "Turn both burners off. ..."


def test_a_fragmented_extraction_still_serves_in_the_pan_with_the_supplied_sentences():
    """The UI's detailed extraction split the steps into fragments ("let it drip over the pot", "dump the pasta into
    the sauce pan", "Stir about 1 min to coat", "Top with basil and parmesan"): the serve cue was lost, and the stir
    was two steps after the drain. The bridge passes a supplied recipe's own sentences as source_steps."""
    import copy

    from recipe_agent.robocasa_bridge import supplied_steps

    frag = ["Bring the salted water in the pasta pot to a boil", "Add the pasta to the sieve", "Cook about 10 min",
            "heat the pan over medium", "cook about 1 min, until fragrant, not brown", "Add the tomatoes and salt",
            "Simmer about 7 min", "Add the shrimp", "Cook 3-4 min, until pink", "Lift the sieve out, let it drip over the pot",
            "add the pasta to the sauce pan", "Stir about 1 min to coat", "Turn both burners off",
            "Top with basil and parmesan"]
    h = handoff("Shrimp Pasta al Pomodoro", [], frag, equipment=["stovetop", "pot", "sieve", "sauté pan"])
    h["requirements"] = copy.deepcopy(SHRIMP_PASTA["requirements"])
    h["recipe"] = dict(SHRIMP_PASTA["recipe"])
    bare = convert(h, ABS, ops_of)["abstract"]
    assert "serve_in" not in bare                                   # the fragments alone lose the serving cue
    h["source_steps"] = supplied_steps(_SUPPLIED["url"])
    assert len(h["source_steps"]) == 7 and supplied_steps("https://example.com/r") == []
    c = convert(h, ABS, ops_of)
    assert c["abstract"]["serve_in"] == "pan" and c["abstract"]["combine"] == {"stir_s": 60}
    job = c["job"]
    assert [o["category"] for o in job["robocasa"]["objects"]] == ["pan", "saucepan", "wooden_spoon"]
    assert job["prompt"].startswith("Cook this recipe, the whole recipe as written")
    assert "The recipe's own steps, as supplied:" in job["prompt"] and "serve in the pan" in job["prompt"]


def test_crushed_tomatoes_is_never_a_fresh_tomato_stand_in_but_a_fresh_tomato_still_is():
    c = convert(SHRIMP_PASTA, ABS, ops_of)
    assert next(m for m in c["mapping"] if "crushed tomatoes" in m["line"])["how"] == "abstract"
    salad = handoff("Tomato Salad", [("1½ pounds tomatoes (cut into wedges)", "tomato", 680.388, "g", False)],
                    ["Toss the tomatoes."], equipment=["bowl"])
    assert convert(salad, ABS, ops_of)["mapping"][0]["kind"] == "tomato"
