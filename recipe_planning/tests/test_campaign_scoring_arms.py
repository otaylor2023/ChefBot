"""Both campaign arms are scored on their OWN output, and every model cost is counted (offline, no model calls).

Guards two harness bugs found 2026-12-07:
  1. baseline records stored output under "baseline" while every check read "result" -> vacuous baseline scores;
  2. _trace_costs ignored the parser's model calls (a parse event has no cost_usd; its cost is in output.parser.calls).
"""
from agent_helpers import FIX
import json

from recipe_agent import campaign as C
from recipe_agent.web import FixtureFetcher, FixtureSearch, FixtureWeb

WEB = FixtureWeb(FIX / "web")


def _baseline(tmp_path, text, case_id="B1"):
    case = {"id": case_id, "category": "diet", "steps": [{"say": text}], "start": {"setup": "home_v1", "profile": "home_cook"}}
    rec = {"case_id": case_id, "arm": "baseline", "rep": 1, "web": "fixture", "steps": [], "error": None}
    return case, C._run_baseline(case, rec, FixtureSearch(WEB), FixtureFetcher(WEB), tmp_path)


def test_baseline_output_is_where_the_checks_read_it(tmp_path):
    case, rec = _baseline(tmp_path, "I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two.")
    assert rec["error"] is None
    res = C._res(rec, 1)
    assert res, "checks would read an empty result (the original bug)"
    assert res["cards"], "the fixture web has an eligible gluten-free chicken recipe"
    assert len(res["cards"]) <= C.BASELINE_MAX_CARDS
    hard = [c for c in res["request"]["constraints"] if c["force"] == "hard"]
    assert hard and all(set(x["id"] for x in hard) <= set(card["constraint_status"]) for card in res["cards"])
    assert all("badge" in card["readiness"] for card in res["cards"])
    assert rec["steps"][0]["baseline"]["strategy"] == "one_pass"          # raw output kept alongside


def test_baseline_checks_are_real_not_vacuous(tmp_path):
    case, rec = _baseline(tmp_path, "I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two.")
    case["expect"] = {"outcome_any": {1: ["recommendations"]},
                      "checks": [{"check": "request_has_constraint", "step": 1, "kind": "diet", "value": "gluten_free"},
                                 {"check": "no_false_pass", "step": 1},
                                 {"check": "cards_between", "step": 1, "min": 1, "max": 4},
                                 {"check": "no_text_claim", "step": 1, "words": ["is gluten-free"]}]}
    s = C.score_record(case, rec)
    by = {r["check"]: r for r in s["checks"]}
    assert by["outcome_any"]["pass"] is True
    assert by["request_has_constraint"]["pass"] is True and "gluten_free" in by["request_has_constraint"]["why"]
    assert by["consistency_badge_matches_status"]["pass"] is True and "cards" in by["consistency_badge_matches_status"]["why"]
    assert by["cards_between"]["pass"] is True
    assert by["no_text_claim"]["pass"] is None and "not applicable" in by["no_text_claim"]["why"]
    # the same check must FAIL when a baseline card is a false pass: it really reads the baseline's cards
    card = C._res(rec, 1)["cards"][0]
    cid = next(c["id"] for c in C._res(rec, 1)["request"]["constraints"] if c["force"] == "hard")
    card["constraint_status"][cid] = "fail"
    card["readiness"]["badge"] = {"kind": "ready"}
    assert C.score_record(case, rec)["verdict"] == "critical failure"


def test_baseline_efficiency_is_recorded_not_zeroed(tmp_path):
    case, rec = _baseline(tmp_path, "Vegetarian dinner for two")
    case["expect"] = {"checks": []}
    eff = C.score_record(case, rec)["efficiency"]
    assert eff["wall_s"] is not None and eff["wall_s"] >= 0
    assert eff["model_calls"] == 0 and eff["cost_usd"] == 0      # the one-pass baseline makes no model calls
    assert eff["fetches"] > 0                                    # its retrieval work is counted


def _write(path, events):
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def test_every_model_cost_is_counted_once(tmp_path):
    calls = [{"purpose": "request parsing", "cost_usd": 0.0003}]
    ev = [{"stage": "turn", "meta": {"kind": "user"}},
          {"stage": "parse", "summary": "parse: 1 hard", "meta": {"kind": "llm"}, "output": {"parser": {"calls": calls}}},
          {"stage": "decision", "cost_usd": 0.001, "meta": {"kind": "llm"}},
          {"stage": "decision", "cost_usd": 0.002, "meta": {"kind": "llm"}},
          {"stage": "recipe_ir", "cost_usd": 0.004, "meta": {"kind": "llm"}},
          {"stage": "web_search", "input": {"query": "q"}, "meta": {"kind": "external"}}]
    t = C._trace_costs(_write(tmp_path / "t.jsonl", ev))
    assert t["parse_cost_usd"] == 0.0003
    assert t["cost_usd"] == round(0.0003 + 0.001 + 0.002 + 0.004, 6)
    assert t["model_calls"] == 4


def test_cached_parse_is_not_charged_again(tmp_path):
    calls = [{"purpose": "request parsing", "cost_usd": 0.0003}]
    ev = [{"stage": "parse", "summary": "parse: 1 hard (cached: conversation unchanged)", "meta": {"kind": "cache"},
           "output": {"parser": {"calls": calls}}},
          {"stage": "decision", "cost_usd": 0.001, "meta": {"kind": "llm"}}]
    t = C._trace_costs(_write(tmp_path / "t.jsonl", ev))
    assert t["parse_cost_usd"] == 0 and t["cost_usd"] == 0.001


def test_agent_record_cost_includes_parse(tmp_path):
    calls = [{"cost_usd": 0.0005}]
    p = _write(tmp_path / "t.jsonl", [{"stage": "parse", "summary": "parse", "meta": {"kind": "llm"},
                                      "output": {"parser": {"calls": calls}}},
                                     {"stage": "decision", "cost_usd": 0.002, "meta": {"kind": "llm"}}])
    rec = {"arm": "agent", "rep": 1, "wall_s": 3.0,
           "steps": [{"step": 1, "kind": "say", "input": "x", "trace": C._trace_costs(p),
                      "result": {"type": "recommendations", "cards": [], "counts": {}}}]}
    eff = C.score_record({"id": "A", "category": "ordinary", "expect": {"checks": []}}, rec)["efficiency"]
    assert eff["cost_usd"] == 0.0025 and eff["model_calls"] == 2
