"""Rule floor and validation rules (Jack, 2026-12-05): no peanut -> nut-free broadening, no restoring withdrawn
restrictions, no invented thresholds for vague time, strict vs inclusive time kept, source text on every addition."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from recipe_agent.request import parse_request, time_comparison
from recipe_agent.request_llm_explore import floor, to_request_explore, validate


def model(turns, constraints=(), unsupported=()):
    return to_request_explore(turns, {"constraints": list(constraints), "unsupported": list(unsupported)})


def con(kind, value, src, force="hard"):
    return {"kind": kind, "value": value, "force": force, "scope": ["shared"], "source_text": src}


def test_peanut_allergy_is_not_broadened_to_nut_free():
    turns = ["My daughter has a peanut allergy, dinner for 4"]
    rules = parse_request(turns[0])
    m = model(turns, [con("exclude_ingredient", "peanut", "My daughter has a peanut allergy")])
    out, notes = floor(m, rules, turns)
    assert not any(c.kind == "diet" and c.value == "nut_free" for c in out.constraints)
    assert any("names peanuts only" in n for n in notes)
    # the model itself saying nut_free for a peanut-only source is narrowed by validation
    m2, fixes = validate(model(turns, [con("diet", "nut_free", "My daughter has a peanut allergy")]), turns)
    assert [(c.kind, c.value) for c in m2.constraints] == [("exclude_ingredient", "peanut")] and fixes
    # floor alone (model missed it): a specific peanut exclusion, never nut_free
    out3, notes3 = floor(model(turns), rules, turns)
    assert ("exclude_ingredient", "peanut") in [(c.kind, c.value) for c in out3.constraints]
    assert not any(c.value == "nut_free" for c in out3.constraints)


def test_generic_nuts_still_floored():
    turns = ["dinner, no nuts please"]
    out, notes = floor(model(turns), parse_request(turns[0]), turns)
    assert any(c.value == "nut_free" for c in out.constraints)


def test_withdrawn_restriction_is_not_restored():
    turns = ["no dairy for me", "actually dairy is fine"]
    rules = parse_request(turns[0])          # a rule request that still carries the earlier restriction
    assert any(c.value == "dairy_free" for c in rules.constraints)
    out, notes = floor(model(turns), rules, turns)
    assert not any(c.value == "dairy_free" for c in out.constraints)
    assert any("withdrawn later" in n for n in notes)


def test_existing_egg_exclusion_not_turned_into_diet():
    turns = ["breakfast for 2", "we have no eggs actually"]
    m = model(turns, [con("exclude_ingredient", "egg", "we have no eggs actually")])
    rules = parse_request(" ".join(turns))
    out, notes = floor(m, rules, turns)
    assert [(c.kind, c.value) for c in out.constraints] == [("exclude_ingredient", "egg")]


def test_vague_time_gets_no_threshold():
    turns = ["something quick for dinner"]
    m, fixes = validate(model(turns, [con("max_time", "30", "something quick")]), turns)
    assert not any(c.kind == "max_time" for c in m.constraints)
    assert any(u.text == "something quick" and u.force == "soft" for u in m.unsupported)
    out, _ = floor(m, parse_request(turns[0]), turns)          # the rules' 'quick ~30' is soft: never floored
    assert not any(c.kind == "max_time" for c in out.constraints)


def test_strict_vs_inclusive_time():
    assert time_comparison("under 15 min") == "under"
    assert time_comparison("less than 20 minutes") == "under"
    assert time_comparison("15 minutes or less") == "at_most"
    assert time_comparison("at most 15 min") == "at_most"
    assert time_comparison("in 20 minutes") == "at_most"
    m, _ = validate(model(["under 15 min"], [con("max_time", "14", "under 15 min")]), ["under 15 min"])
    c = next(c for c in m.constraints if c.kind == "max_time")
    assert (c.value, c.comparison) == ("15", "under")
    assert next(c for c in parse_request("dinner in 15 minutes or less").constraints if c.kind == "max_time").comparison == "at_most"


def test_strict_limit_checked_strictly():
    from agent_helpers import HOME, cand, kitchen
    from recipe_agent.checks import evaluate
    c15 = cand(["1 cup rice"], total=15)
    snap = kitchen([])
    def verdict(text):
        req = parse_request(text)
        r = evaluate(c15, req, snap, HOME)
        return [b.explanation for b in r.blockers if "total time" in b.explanation]
    assert verdict("dinner under 15 minutes")                 # 15 is not under 15
    assert not verdict("dinner in 15 minutes or less")        # 15 is at most 15


def test_every_floor_addition_records_source_text():
    turns = ["dinner, no meat, no dairy, no gluten, no soy, no nuts, under 10 minutes"]
    out, notes = floor(model(turns), parse_request(turns[0]), turns)
    added = [n for n in notes if n.startswith("rule floor added hard ")]
    assert added and all("(source: '" in n for n in added)
    assert all(c.source_text and c.source_text.lower() in turns[0].lower() for c in out.constraints)
