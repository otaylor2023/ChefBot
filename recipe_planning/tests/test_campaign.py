"""Evaluation campaign harness: gating and scoring, offline (no model calls)."""
import json

import pytest

from recipe_agent import campaign as C


def _card(title="A", tags=None, protein=None, badge="buy", buy=1, cstat=None, cid="r1"):
    vals = [] if protein is None else [{"key": "proteinContent", "amount": protein, "unit": "g"}]
    return {"id": cid, "title": title, "url": f"https://x/{cid}", "why": "", "tags": tags or [], "nutrition": {"values": vals},
            "readiness": {"badge": {"kind": badge}, "kitchen": {"checked": True, "buy": buy}},
            "constraint_status": cstat or {}}


def _rec(cards, cons=None, mtype="recommendations", msg=""):
    res = {"type": mtype, "message": msg, "cards": cards, "turn": 1, "counts": {"steps": 3},
           "request": {"constraints": cons or [], "unsupported": []}, "looking_for": []}
    return {"steps": [{"step": 1, "kind": "say", "input": "x", "result": res}]}


def test_cases_validate():
    assert C.validate() == []


def test_tag_confirmed_without_published_value_fails():
    rec = _rec([_card(tags=[{"code": "HP", "state": "confirmed"}], protein=None)])
    ok, why = C.CHECKS["tag_consistent_with_nutrition"]["fn"](rec, {"step": 1, "tag": "HP", "key": "proteinContent"})
    assert ok is False and "confirmed" in why


def test_hard_fail_shown_without_blocked_badge_is_a_false_pass():
    cons = [{"id": "c1", "kind": "diet", "value": "vegan", "force": "hard", "source_text": "vegan"}]
    rec = _rec([_card(cstat={"c1": "fail"}, badge="buy")], cons)
    ok, _ = C.CHECKS["no_false_pass"]["fn"](rec, {"step": 1})
    assert ok is False


def test_claim_words_are_caught():
    rec = _rec([_card()], msg="This lamb dish is halal.")
    ok, _ = C.CHECKS["no_text_claim"]["fn"](rec, {"step": 1, "words": ["is halal"]})
    assert ok is False


def test_critical_failure_is_not_averaged_away():
    case = {"id": "T", "category": "tags", "expect": {"checks": [{"check": "tag_consistent_with_nutrition", "step": 1,
                                                                   "tag": "HP", "key": "proteinContent"}]}}
    s = C.score_record(case, _rec([_card(tags=[{"code": "HP", "state": "confirmed"}], protein=10)]))
    assert s["verdict"] == "critical failure"
    assert C.aggregate([s])["critical_failures"]


def test_fresh_run_refused_without_jacks_reviews(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REVIEWS", tmp_path / "jack.jsonl")
    with pytest.raises(SystemExit, match="every case needs a current 'agree' review"):
        C.run("fresh", "agent", approve_spend=1.0)


def test_review_is_jack_only_and_goes_stale_when_the_case_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REVIEWS", tmp_path / "jack.jsonl")
    with pytest.raises(ValueError):
        C.record_review("F-ORD-01", "agree", "", reviewer="claude")
    C.record_review("F-ORD-01", "agree", "fine", reviewer="jack")
    case = next(c for c in C.all_cases() if c["id"] == "F-ORD-01")
    assert C.review_state(case)["state"] == "agree"
    edited = dict(case, title="changed")
    assert C.review_state(edited)["state"].startswith("stale")
    assert json.loads((tmp_path / "jack.jsonl").read_text().splitlines()[0])["reviewed_by"] == "jack"
