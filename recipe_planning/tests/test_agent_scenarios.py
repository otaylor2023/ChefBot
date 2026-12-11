"""Scenario testing, recheck, selection staleness, manual regression cases, and model-response recording.
All offline (fixture web; recorded responses)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recipe_agent import scenario as S  # noqa: E402
from recipe_agent.agent import recheck_candidates, run_agent  # noqa: E402
from recipe_agent.capability import load_profile  # noqa: E402
from recipe_agent.cases import replay_case, save_case  # noqa: E402
from recipe_agent.checks import evaluate_with_variants  # noqa: E402
from recipe_agent.contracts import MealRequest, RecipeCandidate  # noqa: E402
from recipe_agent.handoff import build_handoff  # noqa: E402
from recipe_agent.request import parse_request  # noqa: E402
from recipe_agent.snapshot import load_snapshot  # noqa: E402
from recipe_agent.web import make_providers  # noqa: E402

KIT = ROOT / "fixtures" / "kitchens"
REQ = "I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two."


def _run(tmp_path, profile="home_cook", req_text=REQ):
    req = parse_request(req_text)
    snap = load_snapshot(KIT / "home_v1.json")
    prof = load_profile(profile)
    s, f = make_providers("fixture", ROOT / "fixtures" / "web")
    d = tmp_path / "run"
    res, _ = run_agent(req, snap, prof, s, f, run_dir=d, run_id="run")
    return req, snap, prof, res.to_json(), d


def _tamari(res):
    cid = next(k for k, v in res["candidates"].items() if "Tamari" in v["title"])
    return cid, RecipeCandidate.model_validate(res["candidates"][cid])


def test_deliberate_scenarios_are_reproducible_and_exercise_their_dimension(tmp_path):
    req, snap, prof, res, _ = _run(tmp_path)
    _, cand = _tamari(res)
    for kind in S.KINDS:
        s1, p1, _ = S.generate(kind, 3, snap, prof, cand, req)
        s2, p2, _ = S.generate(kind, 3, snap, prof, cand, req)
        assert s1.fingerprint() == s2.fingerprint() and p1.fingerprint() == p2.fingerprint()
        rec = json.loads(evaluate_with_variants(cand, req, s1, p1).model_dump_json())
        chk = S.check_expectation(s1, rec)
        assert chk["ok"], (kind, chk)
        assert s1.scenario["kind"] == kind and "+scenario" in s1.id
    s_full, p_full, _ = S.generate("fully_stocked", 3, snap, prof, cand, req)
    assert evaluate_with_variants(cand, req, s_full, p_full).label == "eligible"


def test_assumptions_change_inputs_not_verdicts_or_diet(tmp_path):
    req, snap, prof, res, _ = _run(tmp_path)
    # a recipe excluded for soy sauce under the hard gluten-free rule stays excluded under every assumption
    excl = next(RecipeCandidate.model_validate(v) for v in res["candidates"].values()
                if any(r["candidate_id"] == v["id"] and r["label"] == "excluded" and r["dimensions"]["dietary"] == "fail"
                       for r in res["recommendations"]))
    s2, p2 = S.assume(snap, prof, skills=True, equipment=True, quantities=True)
    r = evaluate_with_variants(excl, req, s2, p2)
    assert r.label == "excluded" and r.dimensions["dietary"] == "fail"
    # missing ingredients stay missing under "sufficient quantities"
    s3, _ = S.assume(snap, prof, quantities=True)
    assert {i.name for i in s3.ingredients} == {i.name for i in snap.ingredients}
    assert all(i.quantity_assumption == "sufficient" for i in s3.ingredients)
    # an assumed profile never claims to be the real robot
    _, pr = S.assume(snap, load_profile("chefbot_real"), skills=True)
    assert pr.environment == "simulation" and "ASSUMED" in pr.name and pr.scenario


def test_recheck_records_scenario_in_result_and_trace(tmp_path):
    req, snap, prof, res, _ = _run(tmp_path)
    s2, p2 = S.assume(snap, load_profile("chefbot_real"), skills=True)
    out, tr = recheck_candidates(res, req, s2, p2, run_dir=tmp_path / "rc", run_id="rc")
    j = out.to_json()
    assert j["parent_run"] == "run" and j["metrics"]["searches"] == 0 and j["scenario"]["profile"]
    assert any(e.stage == "scenario" for e in tr.events)
    assert set(j["candidates"]) == set(res["candidates"])


def test_selection_rechecks_edited_inputs_even_with_same_id(tmp_path):
    req, snap, prof, res, _ = _run(tmp_path)
    cid, cand = _tamari(res)
    orig = next(r for r in res["recommendations"] if r["candidate_id"] == cid)
    assert orig["label"] == "eligible"
    edited = snap.model_copy(update={"ingredients": [i for i in snap.ingredients if i.name != "tamari"]})
    assert edited.ref() == snap.ref()                       # same id@version, different content
    from recipe_agent.contracts import Recommendation
    h = build_handoff("run", cand, Recommendation.model_validate(orig), req, edited, prof,
                      run_snapshot_ref=snap.ref(), run_snapshot_fp=res["inputs"]["snapshot"],
                      run_profile_fp=res["inputs"]["profile"])
    assert h.eligibility == "blocked" and h.label != "eligible"
    assert h.validation["stale_snapshot"] and h.validation["label_changed_on_recheck"]
    assert any("same id/version but edited content" in a for a in h.assumptions)
    # scenario assumptions are carried into the handoff
    s2, p2 = S.assume(snap, prof, quantities=True)
    h2 = build_handoff("run", cand, None, req, s2, p2, run_snapshot_fp=res["inputs"]["snapshot"])
    assert h2.scenario and h2.validation["simulated_inputs"]
    assert any(a.startswith("SCENARIO ASSUMPTION") for a in h2.assumptions)


def test_manual_case_saves_failures_and_replays(tmp_path):
    req, snap, prof, res, d = _run(tmp_path)
    cid, _ = _tamari(res)
    cases = tmp_path / "cases"
    ok = save_case(d, "tamari ok", {"labels": {cid: "eligible"}, "notes": "tamari skillet should pass"}, {"mode": "fixture"}, cases)
    bad = save_case(d, "deliberate failure", {"labels": {cid: "excluded"}, "notes": "I expect it excluded"}, {"mode": "fixture"}, cases)
    c_ok, c_bad = (json.loads((x / "case.json").read_text()) for x in (ok, bad))
    assert c_ok["matches_expectation_at_save"] and not c_bad["matches_expectation_at_save"]
    assert (ok / "recording" / "candidates.json").exists() and c_ok["snapshot"]["id"] == "kitchen-home"
    r = replay_case(ok, tmp_path / "replay_ok")
    assert r["vs_expected"]["ok"] and r["reproduces_saved"]
    r = replay_case(bad, tmp_path / "replay_bad")
    assert not r["vs_expected"]["ok"] and r["vs_expected"]["diffs"]


def test_recheck_case_replays_with_simulated_inputs(tmp_path):
    req, snap, prof, res, d = _run(tmp_path)
    cid, cand = _tamari(res)
    s2, p2, _ = S.generate("one_missing", 5, snap, prof, cand, req)
    rc = tmp_path / "rc"
    recheck_candidates(res, req, s2, p2, run_dir=rc, run_id="rc")
    # seed 5 removes tamari itself, the item carrying the gluten-free label fact: inventory fails AND the diet
    # becomes unknown, so the honest label is needs_clarification (not missing_ingredients)
    expected = evaluate_with_variants(cand, req, s2, p2)
    assert expected.dimensions["inventory"] == "fail"
    case = save_case(rc, "one missing", {"labels": {cid: expected.label}}, {"mode": "fixture"}, tmp_path / "cases")
    c = json.loads((case / "case.json").read_text())
    assert c["kind"] == "recheck" and c["scenario"]["snapshot"]["kind"] == "one_missing"
    r = replay_case(case, tmp_path / "rp")
    assert r["vs_expected"]["ok"] and r["reproduces_saved"]


def test_recorded_model_responses_replay_without_a_model(tmp_path):
    from recipe_agent.llm import RecordedInterpreter, text_key
    gold = sorted((ROOT / "recipes" / "gold").glob("*.gold.json"))[0]
    txt = (ROOT / "recipes" / (gold.name.removesuffix(".gold.json") + ".txt")).read_text()
    rec = tmp_path / "llm"
    rec.mkdir()
    (rec / f"{text_key(txt)}_0.json").write_text(gold.read_text())
    (rec / f"{text_key(txt)}.meta.json").write_text(json.dumps({"model": "openrouter:x", "served": [], "calls": 1}))
    it = RecordedInterpreter(rec)
    out = it(txt)
    assert out is not None and out.recipe is not None and it.model == "recorded:openrouter:x"
    assert it("some other text") is None and it.missing == 1
