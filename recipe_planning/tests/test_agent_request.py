"""Layer: request interpretation (plan table rows 1-4, clarifications, metamorphic paraphrase/correction)."""
from agent_helpers import ROOT  # noqa: F401
import pytest
from recipe_agent.request import apply_structured, parse_request, update_request


def gf(req):
    return [c for c in req.constraints if c.kind == "diet" and c.value == "gluten_free"]


def test_explicit_hard_gluten_free_with_evidence():
    r = parse_request("Dinner must be gluten-free.")
    [c] = gf(r)
    assert c.force == "hard" and "gluten-free" in c.source_text


@pytest.mark.parametrize("text", ["I have celiac; dinner must be gluten-free", "Gluten-free dinner is required",
                                  "It must be gluten-free", "My celiac means no gluten at all"])
def test_paraphrases_keep_the_same_hard_constraint(text):
    [c] = gf(parse_request(text))
    assert c.force == "hard"


def test_hard_versus_soft_wording():
    assert gf(parse_request("I prefer gluten-free"))[0].force == "soft"
    assert gf(parse_request("It must be gluten-free"))[0].force == "hard"


def test_guest_restriction_applies_to_the_shared_meal():
    r = parse_request("I have no restrictions, but my guest needs gluten-free food; we are sharing dinner")
    [c] = gf(r)
    assert c.force == "hard"
    guest = next(g for g in r.guests if g.restrictions)
    assert c.id in guest.restrictions and guest.id in c.scope
    assert any("shared meal" in a for a in r.assumptions)


def test_unmodeled_diet_asks_a_blocking_question():
    r = parse_request("Kosher dinner for 2")
    assert any(q.blocking for q in r.clarifications)


def test_contradiction_is_exposed_not_relaxed():
    r = parse_request("We are vegetarian but it must include chicken")
    kinds = {(c.kind, c.value, c.force) for c in r.constraints}
    assert ("diet", "vegetarian", "hard") in kinds and ("require_ingredient", "chicken", "hard") in kinds
    assert any(q.blocking and len(q.about) == 2 for q in r.clarifications)


def test_mandatory_vs_preferred_protein():
    assert any(c.kind == "require_ingredient" and c.value == "chicken"
               for c in parse_request("It has to have chicken").constraints)
    r = parse_request("A stir fry with chicken")
    assert any(c.kind == "protein" and c.force == "soft" for c in r.constraints)
    assert any("preference" in a for a in r.assumptions)


@pytest.mark.parametrize("text,n", [("dinner for four", 4), ("for 6 people", 6), ("me and 2 guests", 3),
                                    ("4 servings please", 4), ("dinner", None)])
def test_servings(text, n):
    assert parse_request(text).servings == n


def test_correction_keeps_unrelated_restrictions():
    r = parse_request("Gluten-free dinner for two; my friend is allergic to peanuts")
    r2 = update_request(r, "Actually, make that four servings")
    assert r2.servings == 4
    assert {(c.kind, c.value, c.force) for c in r.constraints} <= {(c.kind, c.value, c.force) for c in r2.constraints}


def test_update_never_weakens_a_hard_constraint():
    r = update_request(parse_request("It must be gluten-free"), "I'd prefer gluten-free")
    assert gf(r)[0].force == "hard"


def test_structured_answer_clears_its_question():
    r = parse_request("Kosher dinner for 2")
    q = r.clarifications[0]
    r2 = apply_structured(r, [{"answers": q.id, "kind": "diet", "value": "pork_free", "force": "hard"}])
    assert not r2.clarifications and any(c.value == "pork_free" for c in r2.constraints)


def test_equipment_and_time():
    r = parse_request("No oven tonight, and it has to be done in 30 minutes")
    assert any(c.kind == "avoid_equipment" and c.value == "oven" and c.force == "hard" for c in r.constraints)
    assert any(c.kind == "max_time" and c.value == "30" and c.force == "hard" for c in r.constraints)


def test_negated_time_limit_found_on_heldout_h09():
    # held-out H09 (2026-12-05) found this missing; fixed after the held-out measurement
    r = parse_request("Chicken is a must, and it can't take more than 25 minutes, for two")
    assert any(c.kind == "max_time" and c.value == "25" and c.force == "hard" for c in r.constraints)


def test_hour_phrasings_become_time_limits():
    # found in the first real-model run (2026-12-05): "under an hour" was dropped
    from recipe_agent.request import parse_request
    cases = {"A vegetarian soup for two, ready in under an hour": "60", "dinner within half an hour": "30",
             "must be done in less than 2 hours": "120", "no more than an hour and a half please": "90"}
    for text, mins in cases.items():
        got = [c.value for c in parse_request(text).constraints if c.kind == "max_time"]
        assert got == [mins], (text, got)
