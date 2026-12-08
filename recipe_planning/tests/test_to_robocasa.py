"""recipe_ir.to_robocasa: a selected recipe -> RoboCasa job, with original vs adapted compatibility kept apart."""
from recipe_agent.capability import cue_operations
from recipe_ir.to_robocasa import convert, job_yaml, load_profile

PROFILE = load_profile()


def ops_of(text):
    verbs, styles = cue_operations(text)
    return verbs, styles


def handoff(title, ingredients, steps, equipment=(), eligibility="ready"):
    return {"run_id": "sess", "candidate_id": "r_x", "eligibility": eligibility,
            "recipe": {"title": title, "url": "https://example.test/r", "content_hash": "abc"},
            "requirements": {"ingredients": [{"id": f"i{n}", "source_line": line, "name": name, "amount": amt,
                                              "unit": unit, "optional": opt}
                                             for n, (line, name, amt, unit, opt) in enumerate(ingredients, 1)],
                             "equipment": [{"name": e} for e in equipment]},
            "steps": [{"id": f"s{n}", "text": t, "operations": ops_of(t)[0], "depends_on": []} for n, t in enumerate(steps, 1)]}


FRIED = handoff("Za'atar fried eggs",
                [("2 tablespoons olive oil", "olive oil", 30, "ml", False), ("4 large eggs", "large eggs", 4, "count", False),
                 ("1 teaspoon za'atar", "za'atar", 1, "tsp", False), ("salt to taste", "salt", None, None, False)],
                ["Heat the olive oil in a skillet over medium heat.", "Crack the eggs into the skillet.",
                 "Fry until the whites are set.", "Sprinkle with za'atar and salt.", "Transfer to a plate."],
                equipment=["stovetop", "skillet"])


def test_fried_eggs_adapted_runs_but_published_does_not():
    c = convert(FRIED, PROFILE, ops_of)
    assert c["original"]["compatible"] is False
    assert c["adapted"]["compatible"] is True and not c["adapted"]["blockers"]
    kinds = {a["kind"] for a in c["adapted"]["adaptations"]}
    assert {"omitted", "quantity"} <= kinds            # oil, za'atar, salt out; 4 eggs -> one
    assert [m["how"] for m in c["mapping"]] == ["omitted", "exact", "omitted", "omitted"]
    assert any(s["status"] == "omitted" and "Sprinkle" in s["text"] for s in c["steps"])
    job = c["job"]
    assert job["robocasa"]["success"]["require"] == [r"(cracked_)?egg(_\d+)?: on plate", r"(cracked_)?egg(_\d+)?: cook state = set"]
    assert [o["category"] for o in job["robocasa"]["objects"]] == ["egg", "pan", "plate"]
    assert job["source"]["url"] == "https://example.test/r" and job["source"]["candidate_id"] == "r_x"
    assert "ADAPTED variant" in job["prompt"] and "olive oil" in " ".join(job["source"]["left_out"])
    assert job_yaml(c).startswith("# Za'atar fried eggs")


def test_frittata_cheeses_are_labelled_stand_ins_and_merged():
    h = handoff("Frittata", [("8 eggs", "eggs", 8, "count", False),
                             ("0.1 lb Pecorino cheese to be grated", "Pecorino cheese", 0.1, "lb", False),
                             ("0.1 lb Parmigiano Reggiano cheese to be grated", "Parmigiano Reggiano cheese", 0.1, "lb", False),
                             ("extra virgin olive oil to grease the pan", "extra virgin olive oil", 1, "tsp", False)],
                ["Crack the eggs into a large bowl, then beat them lightly with a fork.",
                 "Grate the Pecorino cheese.", "Pour in the grated cheese.",
                 "Heat the oil in a non-stick pan.", "Add the beaten eggs and cook over low heat for 8 minutes, covering the pan with a lid."],
                equipment=["bowl", "fork", "pan", "lid", "grater"])
    c = convert(h, PROFILE, ops_of)
    assert c["adapted"]["compatible"], c["adapted"]["blockers"]
    kinds = [a["kind"] for a in c["adapted"]["adaptations"]]
    assert kinds.count("stand_in") == 2 and "merged" in kinds and "form" in kinds and "tool" in kinds
    assert {o["category"] for o in c["job"]["robocasa"]["objects"]} >= {"egg", "cheese", "pan", "bowl", "plate"}


def test_a_cut_blocks_and_no_job_is_written():
    h = handoff("Caramelized onions", [("3 yellow onions", "yellow onions", 3, "count", False),
                                       ("2 tablespoons butter", "butter", 2, "tbsp", False)],
                ["Slice the onions thinly.", "Melt the butter in a skillet.", "Cook the onions for 40 minutes, stirring."],
                equipment=["knife", "cutting board", "skillet"])
    c = convert(h, PROFILE, ops_of)
    assert c["adapted"]["compatible"] is False and c["job"] is None
    assert any(b["kind"] == "action" and "Slice" in b["subject"] for b in c["adapted"]["blockers"])
    assert any(s["status"] == "blocked" for s in c["steps"])


def test_liquids_and_unknown_foods_block():
    h = handoff("Garlic soup", [("4 cups chicken stock", "chicken stock", 4, "cup", False),
                                ("6 cloves garlic", "garlic", 6, "clove", False)],
                ["Bring the stock to a simmer.", "Add the garlic."], equipment=["large pot"])
    c = convert(h, PROFILE, ops_of)
    assert not c["adapted"]["compatible"]
    whys = " ".join(b["why"] for b in c["adapted"]["blockers"])
    assert "liquid" in whys and "garlic" in whys


def test_seasoning_names_as_the_extractor_writes_them():
    h = handoff("Eggs", [("2 large eggs", "large eggs", 2, "count", False), ("2 tsp za'atar", "za atar", 2, "tsp", False)],
                ["Fry the eggs in a skillet."], equipment=["skillet"])
    c = convert(h, PROFILE, ops_of)
    assert c["adapted"]["compatible"] and c["mapping"][1]["how"] == "omitted"


def test_steps_about_left_out_items_and_a_ramekin_are_labelled():
    h = handoff("Fried egg", [("1 large egg", "large egg", 1, "count", False), ("1 tbsp olive oil", "olive oil", 1, "tbsp", False)],
                ["Crack your egg in a ramekin or small dish.", "Warm a nonstick skillet over medium-high heat.",
                 "Add the olive oil", "Tilt the pan around to spread the oil", "Carefully add the egg to the hot oil",
                 "Cook for about 2 to 3 minutes."], equipment=["skillet"])
    c = convert(h, PROFILE, ops_of)
    st = {s["text"][:12]: s["status"] for s in c["steps"]}
    assert st["Crack your e"] == "adapted" and st["Warm a nonst"] == "kept"
    assert st["Add the oliv"] == "omitted" and st["Tilt the pan"] == "omitted"
    assert st["Carefully ad"] == "kept"           # it names the egg, which is kept
    assert any("ramekin" in a["change"] for a in c["adapted"]["adaptations"])
    assert c["original"]["compatible"] is False and c["adapted"]["compatible"]


def test_not_a_stand_in():
    h = handoff("Sweet potato hash", [("1 sweet potato", "sweet potato", 1, "count", False)],
                ["Cook the sweet potato in a skillet."], equipment=["skillet"])
    c = convert(h, PROFILE, ops_of)
    assert c["mapping"][0]["how"] == "blocked"
