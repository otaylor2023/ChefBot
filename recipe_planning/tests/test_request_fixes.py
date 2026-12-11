"""Regression tests for request-parser defects found by the exploratory suite run1 (2026-12-05). Wording is varied
from the suite on purpose; these are regression checks, not evidence of generalization."""
from recipe_agent.request import parse_request as P, update_request as U


def cons(r):
    return {(c.kind, c.value, c.force) for c in r.constraints}


def test_no_nuts_and_variants_are_nut_free():
    for t in ["no nuts please", "dinner, no peanuts", "nut free snack"]:
        assert ("diet", "nut_free", "hard") in cons(P(t)), t


def test_pescatarian_is_unsupported_and_blocks():
    r = P("pescatarian dinner for 2")
    assert any("pesc" in u.text for u in r.unsupported) and any(q.blocking for q in r.clarifications)
    assert ("diet", "vegetarian", "hard") not in cons(r)


def test_broken_equipment_phrasings():
    for t in ["our oven is broken", "the blender doesn't work", "microwave is dead"]:
        assert any(c.kind == "avoid_equipment" for c in P(t).constraints), t


def test_filler_and_pronouns_never_become_ingredients():
    r = P("no wait, no onions, my roommate hates them")
    vals = {c.value for c in r.constraints}
    assert "wait" not in vals and "them" not in vals and any("onion" in v for v in vals)
    r = P("we ran out of milk so something without it")
    assert {c.value for c in r.constraints if c.kind == "exclude_ingredient"} == {"milk"}
    assert not [c for c in P("no eggs actually").constraints if c.kind == "exclude_ingredient"]


def test_nonfood_no_phrases_are_unsupported_not_exclusions():
    for t, txt in [("nothing that needs cooking, no cooking at all", "no cooking"), ("no shopping please", "no shopping"),
                   ("just pantry stuff, no fresh stuff", "no fresh")]:
        r = P(t)
        assert not [c for c in r.constraints if c.kind == "exclude_ingredient"], t
        assert any(txt in u.text for u in r.unsupported), t


def test_followup_replaces_time_cuisine_and_skipped_item():
    r = U(P("quick dinner under 25 min"), "actually 45 minutes is fine")
    assert [c.value for c in r.constraints if c.kind == "max_time"] == ["45"]
    r = U(P("italian dinner for 2"), "change of plan, make it korean")
    assert {c.value for c in r.constraints if c.kind == "cuisine"} == {"korean"}
    r = U(P("noodles with beef"), "actually skip the beef, use tofu")
    assert "beef" not in {c.value for c in r.constraints if c.kind == "protein"}
    assert "tofu" in {c.value for c in r.constraints if c.kind == "protein"}


def test_diet_followup_never_dropped_and_conflicting_pref_dropped():
    r = U(P("pork dinner"), "my guest is vegan")
    assert ("diet", "vegan", "hard") in cons(r) and not [c for c in r.constraints if c.kind == "protein" and c.value == "pork"]
    r = U(P("vegan curry"), "actually make it for 6")
    assert ("diet", "vegan", "hard") in cons(r) and r.servings == 6


def test_diet_with_exception_is_not_proxied():
    r = P("vegetarian but fish is fine")
    assert ("diet", "vegetarian", "hard") not in cons(r)
    assert any("fish" in u.text and u.force == "hard" for u in r.unsupported)
    r = P("dairy free but eggs are fine")             # eggs do not conflict with dairy-free: keep the diet
    assert ("diet", "dairy_free", "hard") in cons(r) and not [c for c in r.constraints if c.value == "egg"]


def test_contradictions_and_impossible_inputs_ask():
    assert any(q.blocking for q in P("gluten-free cake with all-purpose flour").clarifications)
    assert any(q.blocking for q in P("I'm allergic to a lot of things, surprise me").clarifications)
    assert any(q.blocking for q in P("same as last night please").clarifications)


def test_servings_counts():
    assert P("family of 6 dinner").servings == 6
    assert P("a dozen muffins").servings == 12
    assert P("simmer it for 30 minutes").servings is None


def test_descriptors_are_soft_unsupported_and_use_up_is_soft():
    r = P("something crispy and cheap")
    assert {u.text for u in r.unsupported} >= {"crispy", "cheap"} and all(u.force == "soft" for u in r.unsupported)
    assert not any(q.blocking for q in r.clarifications)
    r = P("need to use up a bunch of kale")
    assert ("require_ingredient", "kale", "soft") in cons(r)
    assert not [c for c in P("been eating a lot of pasta").constraints if c.kind == "require_ingredient"]


def test_guest_scope_across_clauses():
    r = P("no sesame, my wife is allergic")
    c = next(c for c in r.constraints if c.value == "sesame")
    assert any(g.label.lower().startswith("my wife") and g.id in c.scope for g in r.guests)


# ---- patterns from the fresh-1 / fresh-2 sets (regression after those fixes; varied wording)
def test_negated_diet_nouns():
    assert ("diet", "gluten_free", "hard") in cons(P("my dad can't have gluten"))
    assert ("diet", "dairy_free", "hard") in cons(P("she avoids dairy"))
    r = P("my brother won't eat pork")
    assert ("diet", "pork_free", "hard") in cons(r) and not [c for c in r.constraints if c.value == "pork" and c.kind != "diet"]


def test_tolerated_food_is_not_a_preference():
    r = P("vegetarian, but eggs and cheese are fine")
    assert not [c for c in r.constraints if c.kind == "protein"]


def test_time_force_comes_from_its_own_segment():
    r = P("dinner within 20 minutes, garlicky if possible")
    assert ("max_time", "20", "hard") in cons(r)


def test_nothing_with_and_correction_of_protein():
    assert ("exclude_ingredient", "olive", "hard") in {(c.kind, c.value.rstrip("s"), c.force) for c in P("anything, just nothing with olives").constraints}
    r = U(P("tofu stir fry"), "actually make it shrimp instead")
    assert {c.value for c in r.constraints if c.kind == "protein"} == {"shrimp"}


def test_history_with_today_and_neither():
    r = P("had korean yesterday and mexican today, so neither of those")
    assert {m.cuisine for m in r.recent_meals} == {"korean", "mexican"}
    assert set(r.variety.avoid) == {"korean", "mexican"} and not [c for c in r.constraints if c.kind == "cuisine"]


def test_explicit_incompatible_food_conflict_asks():
    assert any(q.blocking for q in P("vegetarian lasagna with real beef").clarifications)
    assert not any(q.blocking for q in P("vegan mac and cheese").clarifications)


def test_history_food_words_do_not_steer_search():
    from recipe_agent.agent import QueryPlanner
    qs = QueryPlanner().initial(P("we had a huge taco lunch. something for dinner?"))
    assert all("lunch" not in q.terms and "tacos" not in q.terms and "taco" not in q.terms for q in qs)


def test_lunchbox_and_pork_free_search():
    from recipe_agent.agent import QueryPlanner
    assert P("school lunchbox ideas, no nuts").meal == "lunch"
    q = QueryPlanner().initial(P("my uncle won't eat pork, dinner for 4"))[0]
    assert "pork-free" not in q.terms and "pork" in q.exclude


def test_alternatives_never_crash_on_edge_or():
    from recipe_agent.checks import _alternatives
    for t in ["or", "salt or", "butter,or olive oil", "1 cup water (or)"]:
        _alternatives(t)
    assert _alternatives("butter or olive oil") == ["butter", "olive oil"]


def test_slow_cooker_chili_keeps_dish_and_equipment_and_explains_conflict():
    from recipe_agent.agent import QueryPlanner, _with_kitchen_notes
    from recipe_agent.snapshot import load_snapshot
    from pathlib import Path
    req = P("slow cooker chili, I'll be out all day")
    qs = QueryPlanner().initial(req)
    assert "slow cooker" in qs[0].terms and "chili" in qs[0].terms          # neither is dropped or converted
    snap = load_snapshot(Path(__file__).resolve().parents[1] / "fixtures" / "kitchens" / "home_v1.json")
    notes = [q for q in _with_kitchen_notes(req, snap).clarifications if q.id.startswith("k:")]
    assert len(notes) == 1 and not notes[0].blocking
    assert "slow cooker chili" in notes[0].question and "alternative" in notes[0].question
    assert not any(q.blocking for q in req.clarifications)                 # the request itself is unchanged


def test_title_named_appliance_is_required_equipment():
    from pathlib import Path
    from recipe_agent.capability import load_profile
    from recipe_agent.checks import evaluate
    from recipe_agent.contracts import RecipeCandidate
    from recipe_agent.snapshot import load_snapshot
    root = Path(__file__).resolve().parents[1]
    cand = RecipeCandidate.model_validate({"id": "x", "url": "https://example.org/c", "title": "Slow-Cooker Chili",
                                           "source_kind": "json-ld", "ingredients": [], "steps": [], "equipment": [],
                                           "fetched_at": "2026-12-05T00:00:00Z", "content_hash": "0", "servings": None})
    r = evaluate(cand, P("slow cooker chili"), load_snapshot(root / "fixtures/kitchens/home_v1.json"), load_profile("home_cook"))
    assert any(b.dimension == "equipment" and b.subject == "slow cooker" for b in r.blockers)


def test_inventory_accepts_a_listed_alternative():
    from pathlib import Path
    from recipe_agent.capability import load_profile
    from recipe_agent.checks import evaluate
    from recipe_agent.contracts import RecipeCandidate
    from recipe_agent.extract import parse_ingredient
    from recipe_agent.snapshot import load_snapshot
    root = Path(__file__).resolve().parents[1]
    ing = parse_ingredient(1, "2 tbsp ghee (or butter)")
    cand = RecipeCandidate.model_validate({"id": "x", "url": "https://example.org/c", "title": "Eggs", "source_kind": "json-ld",
                                           "ingredients": [ing.model_dump()], "steps": [], "equipment": [],
                                           "fetched_at": "2026-12-05T00:00:00Z", "content_hash": "0", "servings": None})
    r = evaluate(cand, P("eggs"), load_snapshot(root / "fixtures/kitchens/home_v1.json"), load_profile("home_cook"))
    inv = [x for x in r.results if x.dimension == "inventory"]
    assert inv and inv[0].verdict == "pass" and "allows 'butter'" in " ".join(e.text for e in inv[0].evidence)


def test_a_method_word_is_not_an_ingredient_exclusion():
    """The model once read "a fresh no-cook tomato side" as exclude tomato. An exclusion needs the person's own
    negation of the ingredient; without one it is recorded as an assumption, not a restriction."""
    from recipe_agent.request_llm import to_request
    bad = {"constraints": [{"kind": "exclude_ingredient", "value": "tomato", "force": "hard",
                            "source_text": "no-cook tomato side"}]}
    r = to_request("a fresh no-cook tomato side for a hot evening", bad)
    assert not [c for c in r.constraints if c.kind == "exclude_ingredient"]
    assert any("tomato" in a for a in r.assumptions)
    for text in ("no tomatoes please", "a side without the tomato", "I'm allergic to tomato", "tomato-free salad",
                 "a no-cook side, no tomato"):
        r = to_request(text, {"constraints": [{"kind": "exclude_ingredient", "value": "tomato", "force": "hard",
                                                 "source_text": text}]})
        assert [c.value for c in r.constraints if c.kind == "exclude_ingredient"] == ["tomato"], text


def test_validate_does_not_turn_a_no_cook_dish_into_an_exclusion():
    from recipe_agent.contracts import Constraint, MealRequest
    from recipe_agent.request_llm_explore import validate
    text = "a fresh no-cook tomato side for a hot evening"
    req = MealRequest(id="r", text=text, constraints=[Constraint(id="c1", kind="dish", value="tomato side", force="soft",
                                                                 source_text=text)])
    out, fixes = validate(req, [text])
    assert [(c.kind, c.value) for c in out.constraints] == [("dish", "tomato side")] and not fixes
    neg = "a side, not tomato"
    req = MealRequest(id="r", text=neg, constraints=[Constraint(id="c1", kind="require_ingredient", value="tomato",
                                                                force="soft", source_text=neg)])
    out, _ = validate(req, [neg])
    assert [(c.kind, c.value) for c in out.constraints] == [("exclude_ingredient", "tomato")]
