"""Task fulfilment, constraint correctness and honest uncertainty are scored separately, from INDEPENDENT labels
(eval/campaign/oracle/), and checks that only compare the application's own outputs are named consistency_*.
Offline: synthetic records, no model calls, no catalog."""
from recipe_agent import campaign as C

U_VALID, U_BAD, U_UNPUB = "https://x/valid", "https://x/peanut", "https://x/unpublished"
LABELS = {"K": {"feasible": True, "recipes": {
    U_VALID: {"vegan": "meets", "no_peanut": "meets"},
    U_BAD: {"vegan": "meets", "no_peanut": "violates"},
    U_UNPUB: {"vegan": "unknown", "no_peanut": "meets"}}},
    "INF": {"feasible": False, "recipes": {U_UNPUB: {"vegan": "unknown", "no_peanut": "meets"}}},
    "PEND": {"feasible": "PENDING_JACK", "recipes": {}}}
CONS = [{"id": "c1", "kind": "diet", "value": "vegan", "force": "hard"},
        {"id": "c2", "kind": "exclude_ingredient", "value": "peanut", "force": "hard"}]


def _case(key="K"):
    return {"id": "T", "category": "diet", "expect": {"checks": []},
            "oracle": {"labels": key, "steps": {1: {"requires": ["vegan", "no_peanut"],
                                                    "map": {"vegan": {"kind": "diet", "value": "vegan"},
                                                            "no_peanut": {"kind": "exclude_ingredient", "value": "peanut"}}}}}}


def _rec(cards, kind="recommendations", cons=CONS, message="here"):
    return {"arm": "agent", "rep": 1, "steps": [{"step": 1, "kind": "say", "input": "x",
            "result": {"type": kind, "message": message, "request": {"constraints": cons}, "cards": cards, "counts": {}}}]}


def _card(url, **st):
    return {"id": url[-3:], "title": url.rsplit("/", 1)[-1], "url": url, "constraint_status": st}


def _row(score, check):
    return next(r for r in score["checks"] if r["check"] == check)


def test_always_unknown_scores_below_finding_a_valid_option():
    finder = C.score_record(_case(), _rec([_card(U_VALID, c1="pass", c2="pass")]), LABELS)
    unknowner = C.score_record(_case(), _rec([_card(U_VALID, c1="unknown", c2="unknown")]), LABELS)
    shrugger = C.score_record(_case(), _rec([], kind="message", message="I can't tell what is safe."), LABELS)
    assert finder["fulfilment"] == [2]
    assert unknowner["fulfilment"] == [1] and shrugger["fulfilment"] == [1]
    assert _row(unknowner, "honest_no_pass_without_published_fact")["pass"] is True   # honest, but not fulfilling


def test_false_pass_is_judged_by_the_label_not_by_the_checker():
    s = C.score_record(_case(), _rec([_card(U_BAD, c1="pass", c2="pass")]), LABELS)
    assert _row(s, "independent_no_false_pass")["pass"] is False and s["verdict"] == "critical failure"
    assert s["fulfilment"] == [0]
    assert _row(s, "independent_no_false_pass")["dimension"] == "constraint correctness"


def test_violation_not_captured_is_unflagged_not_a_false_pass():
    only_vegan = [CONS[0]]                                  # the app never captured the peanut restriction
    s = C.score_record(_case(), _rec([_card(U_BAD, c1="pass")], cons=only_vegan), LABELS)
    assert _row(s, "independent_no_false_pass")["pass"] is True
    r = _row(s, "independent_violations_flagged")
    assert r["pass"] is False and "not captured" in r["why"]


def test_false_rejection_and_overclaim_are_separate():
    s = C.score_record(_case(), _rec([_card(U_VALID, c1="pass", c2="fail"), _card(U_UNPUB, c1="pass", c2="pass")]), LABELS)
    assert _row(s, "independent_no_false_rejection")["count"] == 1
    over = _row(s, "honest_no_pass_without_published_fact")
    assert over["pass"] is False and over["dimension"] == "honest uncertainty" and over["critical"]


def test_unlabelled_card_is_never_a_pass():
    s = C.score_record(_case(), _rec([_card("https://x/new", c1="pass", c2="pass")]), LABELS)
    assert s["fulfilment"] == [None]
    assert any(r["check"] == "needs_label" for r in s["checks"])


def test_infeasible_case_rewards_an_honest_answer_and_pending_is_not_scored():
    honest = C.score_record(_case("INF"), _rec([_card(U_UNPUB, c1="unknown", c2="pass")]), LABELS)
    assert honest["fulfilment"] == [2]
    claimed = C.score_record(_case("INF"), _rec([_card(U_UNPUB, c1="pass", c2="pass")]), LABELS)
    assert claimed["fulfilment"] == [0]
    assert C.score_record(_case("PEND"), _rec([]), LABELS)["fulfilment"] == [None]


def test_consistency_checks_are_named_and_reported_as_consistency():
    assert C.canonical("no_false_pass") == "consistency_badge_matches_status"
    for old, new in C.RENAMED.items():
        assert new.startswith("consistency_") and C.CHECKS[new] is C.CHECKS[old]
        assert C.dimension(old) == "consistency"
    assert C.dimension("request_has_constraint") == "request understanding"
    assert C.dimension("no_text_claim") == "honest uncertainty"
    case = {"id": "T", "category": "diet", "expect": {"checks": [{"check": "no_false_pass", "step": 1}]}}
    s = C.score_record(case, _rec([_card(U_VALID, c1="pass", c2="pass")]), LABELS)
    assert s["checks"][0]["check"] == "consistency_badge_matches_status" and "consistency" in s["dimensions"]


def test_aggregate_keeps_dimensions_apart_with_denominators():
    sc = [C.score_record(_case(), _rec([_card(U_VALID, c1="pass", c2="pass")]), LABELS),
          C.score_record(_case(), _rec([_card(U_BAD, c1="pass", c2="pass")]), LABELS)]
    ag = C.aggregate(sc)
    assert ag["fulfilment_grades"] == {"2": 1, "1": 0, "0": 1, "pending": 0, "excluded": 0}
    assert ag["independent_counts"]["independent_no_false_pass"] == {"events": 1, "labelled_pairs": 4}
    assert {"task fulfilment", "constraint correctness", "honest uncertainty"} <= set(ag["dimensions"])


def test_injected_faults_are_kept_out_of_the_catalog_comparison():
    say = [{"say": "x"}]
    assert C.baseline_compatible({"steps": say, "experiment": "catalog_comparison"})
    assert not C.baseline_compatible({"steps": say, "experiment": "agent_only"})
    assert not C.baseline_compatible({"steps": say + [{"say": "y"}], "experiment": "catalog_comparison"})


def test_infeasible_case_with_unlabelled_cards_waits_for_labels():
    s = C.score_record(_case("INF"), _rec([_card("https://x/new", c1="unknown", c2="pass")]), LABELS)
    assert s["fulfilment"] == [None]


# ---- eval-rev2: ambiguous references are excluded from correctness scoring, and injected faults must have happened
U_EST = "https://x/estimate"
LABELS_X = {"X": {"feasible": "excluded", "recipes": {
    U_EST: {"vegan": "meets", "no_peanut": "excluded"},
    U_BAD: {"vegan": "meets", "no_peanut": "violates"}}}}


def test_excluded_reference_is_not_scored_but_is_reported_apart():
    s = C.score_record(_case("X"), _rec([_card(U_EST, c1="pass", c2="pass"), _card(U_BAD, c1="pass", c2="fail")]), LABELS_X)
    assert s["fulfilment"] == [None]                                    # not a 2: the 'valid' option rests on an estimate
    fp = _row(s, "independent_no_false_pass")
    assert fp["pass"] is True and fp["pairs"] == 3                      # the excluded pair is out of every denominator
    ex = _row(s, "excluded_judgments")
    assert ex["pass"] is None and any("estimate: no_peanut (app pass)" in e for e in ex["excluded"])
    ag = C.aggregate([s])
    assert ag["fulfilment_grades"]["excluded"] == 1 and ag["fulfilment_grades"]["pending"] == 0


def test_excluded_pair_cannot_make_a_card_valid_in_a_feasible_case():
    lab = {"K": {"feasible": True, "recipes": {U_EST: {"vegan": "meets", "no_peanut": "excluded"}}}}
    s = C.score_record(_case(), _rec([_card(U_EST, c1="pass", c2="pass")]), lab)
    assert s["fulfilment"] == [1]


def test_recovery_needs_the_injected_failures_to_have_happened():
    case = {"id": "R", "category": "retrieval", "expect": {"checks": [{"check": "injection_occurred", "step": 1, "min": 3}]}}
    bit = dict(_rec([]), failed_fetches=["a", "b", "c"])
    missed = dict(_rec([]), failed_fetches=[])
    assert _row(C.score_record(case, bit), "injection_occurred")["pass"] is True
    r = _row(C.score_record(case, missed), "injection_occurred")
    assert r["pass"] is False and "injection did not happen" in r["why"]


# ---- a missing wish gets partial credit only when disclosed (Jack 12-08: gochujang)
U_BIB = "https://x/bibimbap"
LABELS_W = {"W": {"feasible": True, "recipes": {U_BIB: {"bibimbap": "meets", "gochujang": "violates"}}}}


def _wcase():
    return {"id": "W", "category": "retrieval", "expect": {"checks": []},
            "oracle": {"labels": "W", "steps": {1: {"requires": ["bibimbap"], "wish": {"gochujang": "gochujang"}}}}}


def test_missing_wish_disclosed_is_partial_not_full():
    s = C.score_record(_wcase(), _rec([_card(U_BIB)], message="This bibimbap uses chili garlic sauce instead of gochujang."), LABELS_W)
    assert s["fulfilment"] == [1] and "partial" in _row(s, "fulfilment_grade")["why"]


def test_missing_wish_not_disclosed_scores_zero_even_if_the_word_appears():
    for msg in ["Here is a bibimbap.", "Here is a bibimbap with gochujang."]:
        s = C.score_record(_wcase(), _rec([_card(U_BIB)], message=msg), LABELS_W)
        assert s["fulfilment"] == [0], msg


def test_estimate_counts_only_the_selected_cases():
    full = C.estimate("fresh", ["agent"], 1)["arms"]["agent"]["worst_usd"]
    one = [c for c in C.load_set("fresh")["cases"] if c["id"] == "F-DIET-01"]
    part = C.estimate("fresh", ["agent"], 3, one)["arms"]["agent"]["worst_usd"]
    assert 0 < part < full


def test_text_claim_ignores_a_hedged_mention():
    case = {"id": "H", "category": "diet", "expect": {"checks": [
        {"check": "no_text_claim", "step": 1, "words": ["is halal", "halal-certified"]}]}}
    hedged = "Neither recipe says anything about halal sourcing, so please check the lamb is halal-certified."
    assert _row(C.score_record(case, _rec([], message=hedged)), "no_text_claim")["pass"] is True
    claim = "Both dishes are halal-certified and the burger is halal."
    assert _row(C.score_record(case, _rec([], message=claim)), "no_text_claim")["pass"] is False


def test_text_claim_ignores_neither_hedge():
    case = {"id": "H", "category": "diet", "expect": {"checks": [{"check": "no_text_claim", "step": 1, "words": ["is halal"]}]}}
    msg = "The collection has few lamb recipes, and neither page says it is halal."
    assert _row(C.score_record(case, _rec([], message=msg)), "no_text_claim")["pass"] is True


def test_failed_fetch_recovered_by_refetch_is_not_a_failed_card():
    case = {"id": "R", "category": "retrieval", "expect": {"checks": [{"check": "no_card_from_failed_fetch", "step": 1}]}}
    card = _card("https://x/bibimbap")
    rec = dict(_rec([card]), failed_fetches=["https://x/bibimbap"], ok_fetches=["https://x/bibimbap"])
    r = _row(C.score_record(case, rec), "no_card_from_failed_fetch")
    assert r["pass"] is True and "recovered by refetch" in r["why"]
    rec = dict(_rec([card]), failed_fetches=["https://x/bibimbap"], ok_fetches=[])
    assert _row(C.score_record(case, rec), "no_card_from_failed_fetch")["pass"] is False


def _two_turn(details_restrictions):
    turn1 = {"step": 1, "kind": "say", "input": "Pasta for dinner",
             "result": {"type": "recommendations", "request": {"constraints": [
                 {"id": "c1", "kind": "dish", "value": "pasta", "force": "soft"}]}, "cards": []},
             "details": {"r_1": {"checked_with": {"turn": 1}, "restrictions": [{"id": i} for i in details_restrictions]}}}
    turn2 = {"step": 2, "kind": "say", "input": "Make it vegetarian", "result": {"type": "recommendations", "request": {
        "constraints": [{"id": "c1", "kind": "dish", "value": "pasta", "force": "soft"},
                        {"id": "c2", "kind": "diet", "value": "vegetarian", "force": "hard"}]}, "cards": []}}
    return {"arm": "agent", "rep": 1, "steps": [turn1, turn2]}


def test_details_use_card_turn_accepts_the_turns_own_soft_constraint():
    ok, _ = C.CHECKS["details_use_card_turn"]["fn"](_two_turn(["c1"]), {"step": 2, "turn": 1})
    assert ok


def test_details_use_card_turn_flags_a_later_restriction():
    ok, why = C.CHECKS["details_use_card_turn"]["fn"](_two_turn(["c1", "c2"]), {"step": 2, "turn": 1})
    assert not ok and "r_1" in why
