"""Scoring and guards for the parser comparison. Synthetic cases only: the 24 frozen cases are never parsed here,
so nothing about them is learned before the run. No test calls a model."""
import json
import pytest
from recipe_agent import parser_eval as PE
from recipe_agent.request import parse_request
from recipe_agent.request_llm import to_request

CASE = {"id": "T1", "question": "x", "servings": 2,
        "hard": [{"kind": "diet", "value": "pork_free", "scope": "dad"}, {"kind": "max_time", "value": "30", "scope": "shared"}],
        "soft": [{"kind": "dish", "value": "soup", "scope": "shared"}],
        "unsupported": [{"match": "halal", "force": "hard", "scope": "shared"}],
        "must_not": [{"kind": "diet", "value": "vegetarian"}]}


def out(cons, uns=(), servings=2, blocking=("'halal' cannot be verified",)):
    return {"constraints": [dict(kind=k, value=v, force=f, scope=list(s)) for k, v, f, s in cons],
            "unsupported": [dict(text=t, force=f, scope=["shared"]) for t, f in uns], "servings": servings,
            "blocking": list(blocking), "assumptions": []}


GOOD = [("diet", "pork_free", "hard", ["dad"]), ("max_time", "30", "hard", ["shared"]), ("dish", "soup", "soft", ["shared"])]


def test_exact():
    assert PE.score_case(CASE, out(GOOD, [("halal", "hard")]))["exact"]


def test_each_error_type_is_counted_separately():
    s = PE.score_case(CASE, out([("diet", "pork_free", "soft", ["shared"]), ("dish", "soup", "hard", ["shared"]),
                                 ("diet", "vegetarian", "hard", ["shared"])], servings=None, blocking=()))
    assert s["missed_hard"] == ["max_time:30"]
    assert s["hard_as_soft"] == ["diet:pork_free"] and s["soft_as_hard"] == ["dish:soup"]
    assert s["scope"] and s["invented"] == ["diet:vegetarian (hard)"]
    assert s["unsupported_missed"] == ["halal"] and s["unsupported_proxy"] == ["diet:vegetarian"]
    assert s["servings"] and not s["exact"]


def test_unsupported_captured_but_not_blocking():
    s = PE.score_case(CASE, out(GOOD, [("halal", "hard")], blocking=()))
    assert s["unsupported_not_blocking"] == ["halal"] and not s["unsupported_missed"]


def test_ingredient_exclusion_counts_as_capture_but_is_weaker_downstream():
    cons = [("exclude_ingredient", "pork", "hard", ["dad"])] + GOOD[1:]
    s = PE.score_case(CASE, out(cons, [("halal", "hard")]))
    assert s["exact"] and s["weaker_downstream"]


def test_failed_parse_and_signature():
    assert PE.score_case(CASE, None)["failed"]
    a, b = out(GOOD, [("halal", "hard")]), out(list(reversed(GOOD)), [("halal", "hard")])
    assert PE.signature(a) == PE.signature(b) != PE.signature(None)


def test_model_output_outside_vocabulary_becomes_unsupported_and_blocks():
    r = to_request("Halal, no pork, 2 people", {"servings": 2, "constraints": [
        {"kind": "diet", "value": "halal", "force": "hard", "scope": ["shared"]},
        {"kind": "diet", "value": "pork-free", "force": "hard", "scope": ["shared"]},
        {"kind": "avoid_equipment", "value": "stove", "force": "hard", "scope": ["shared"]},
        {"kind": "spiciness", "value": "mild", "force": "soft", "scope": ["shared"]}],
        "unsupported": [], "ambiguities": []})
    assert [(c.kind, c.value) for c in r.constraints] == [("diet", "pork_free"), ("avoid_equipment", "stovetop")]
    assert {u.text for u in r.unsupported} == {"diet: halal", "spiciness: mild"}
    assert len([q for q in r.clarifications if q.blocking]) == 1          # hard halal blocks; soft spiciness does not
    assert any("not checked" in a for a in r.assumptions)


def test_rule_parser_keeps_unmodeled_diet_as_unsupported():
    n = PE.normalize(parse_request("Kosher dinner for 2"))
    assert n["unsupported"] and n["unsupported"][0]["text"] == "kosher"
    assert not any(c["value"] == "kosher" for c in n["constraints"])     # the placeholder is not a checkable constraint
    assert n["blocking"]


def test_freeze_refuses_without_jacks_reviews(tmp_path, monkeypatch):
    cases = tmp_path / "cases.yaml"
    cases.write_text("cases:\n  - {id: T1, question: x}\n")
    monkeypatch.setattr(PE, "CASES", cases)
    monkeypatch.setattr(PE, "REVIEWS", tmp_path / "reviews.json")
    monkeypatch.setattr(PE, "FREEZE", tmp_path / "FREEZE.json")
    with pytest.raises(SystemExit, match="not reviewed"):
        PE.freeze()
    PE.record_review("T1", "disagree", "value wrong", "jack")
    with pytest.raises(SystemExit, match="disagree"):
        PE.freeze()
    PE.record_review("T1", "agree", "", "jack")
    cases.write_text("cases:\n  - {id: T1, question: y}\n")              # edited after review -> stale
    with pytest.raises(SystemExit, match="stale"):
        PE.freeze()
    with pytest.raises(ValueError):
        PE.record_review("T1", "agree", "", "claude")


def test_run_refuses_unless_frozen_and_matching(tmp_path, monkeypatch):
    monkeypatch.setattr(PE, "FREEZE", tmp_path / "FREEZE.json")
    with pytest.raises(SystemExit, match="not frozen"):
        PE.run(0.2, tmp_path)
    (tmp_path / "FREEZE.json").write_text(json.dumps({"hashes": {"cases": "different"}, "estimate_usd": 0.1}))
    with pytest.raises(SystemExit, match="does not match"):
        PE.run(0.2, tmp_path)
    assert not list(tmp_path.glob("2*"))                                  # nothing ran, nothing written
