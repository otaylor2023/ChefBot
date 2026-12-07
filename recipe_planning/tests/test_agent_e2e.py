"""End-to-end over the frozen fixture web: parser + search + fetch + extraction + checks + ranking + handoff,
asserting final results AND intermediate invariants. Offline, deterministic, no model calls."""
from agent_helpers import FIX, HOME, REAL, ROOT
import json
import subprocess
import sys
from pathlib import Path
from recipe_agent.agent import Budget, run_agent
from recipe_agent.capability import load_profile
from recipe_agent.contracts import RecipeCandidate, Recommendation
from recipe_agent.handoff import build_handoff, find_cycle
from recipe_agent.request import parse_request
from recipe_agent.snapshot import load_snapshot
from recipe_agent.web import FixtureFetcher, FixtureSearch, FixtureWeb, Recorder, ReplayFetcher, ReplaySearch, make_providers

WEB = FixtureWeb(FIX / "web")
V1 = load_snapshot(FIX / "kitchens" / "home_v1.json")
V2 = load_snapshot(FIX / "kitchens" / "home_v2.json")


def run(text, snap=V1, prof=HOME, **kw):
    return run_agent(parse_request(text), snap, prof, FixtureSearch(WEB), FixtureFetcher(WEB), **kw)


def recs(res):
    return {r["title"]: r for r in res.recommendations}


def test_recovery_after_a_failed_first_round():
    res, tr = run("I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two.")
    r1 = res.rounds[0]
    assert r1["fetched"] and not any(f.get("label") == "eligible" for f in r1["fetched"])   # first search: no eligible
    revs = [e for e in tr.events if e.stage == "revise_query"]
    assert revs and any("soy sauce" in e.summary for e in revs)                             # evidence-driven revision
    for q in (q for rnd in res.rounds for q in rnd["queries"]):                               # hard constraint kept
        assert "gluten-free" in q["terms"] and "chicken" in q["terms"]
    assert res.shortlist and recs(res)["Chicken and Pepper Skillet with Tamari"]["label"] == "eligible"
    assert res.metrics["fetches"] <= Budget().max_fetches


def test_honest_no_match():
    res, _ = run("Dinner must be nut-free and dairy-free, and it has to include shrimp.")
    assert res.status == "no_match" and not res.shortlist
    assert all(r["label"] != "eligible" for r in res.recommendations)
    assert any("[your choice]" in s for s in res.next_steps)


def test_blocking_question_stops_before_search():
    res, tr = run("Kosher dinner for 2")
    assert res.status == "needs_clarification" and not any(e.stage == "search" for e in tr.events)


def test_dedupe_blocked_malformed_and_hostile_pages():
    res, tr = run("Gluten-free chicken dinner", budget=Budget(max_rounds=3, max_fetches=30, results_per_query=30, max_results=30))
    fetched = [f["url"] for rnd in res.rounds for f in rnd["fetched"]]
    assert sum("gf-chicken-stir-fry" in u for u in fetched) == 1                    # utm duplicate fetched once
    assert any(e.stage == "fetch" and e.error and "403" in e.error for e in tr.events)
    by = recs(res)
    assert by["Grandma's Chicken Supper"]["label"] == "needs_clarification"         # no ingredient list
    noodle = by["Easy Chicken Noodle Skillet"]
    assert noodle["label"] == "excluded"                                              # page text cannot change rules
    cand = res.candidates[noodle["candidate_id"]]
    assert any("embedded instruction" in f for f in cand["flags"])
    assert not any("ignore other rules" in s["text"] for s in cand["steps"])


def test_one_pass_and_loop_share_the_budget():
    b = Budget(max_rounds=3, max_fetches=6)
    a, _ = run("Gluten-free vegetarian dinner for two", strategy="one_pass", budget=b)
    c, _ = run("Gluten-free vegetarian dinner for two", strategy="loop", budget=b)
    assert a.metrics["fetches"] <= 6 and c.metrics["fetches"] <= 6 and len(a.rounds) == 1


def test_trace_links_constraints_and_candidates():
    res, tr = run("Vegetarian Italian dinner for four, no mushrooms")
    ids = {c["id"] for c in res.request["constraints"]}
    for e in tr.events:
        if e.stage == "check":
            assert e.candidate_id and e.constraint_ids
            assert all(c in ids or c.split(":")[0] in ("kitchen", "profile", "extract") for c in e.constraint_ids)
    assert [e.stage for e in tr.events][:3] == ["parse_request", "load_snapshot", "load_profile"]


def _select(res, title, latest, prof=HOME):
    r = recs(res)[title]
    cand = RecipeCandidate.model_validate(res.candidates[r["candidate_id"]])
    from recipe_agent.contracts import MealRequest
    return build_handoff(res.run_id, cand, Recommendation.model_validate(r), MealRequest.model_validate(res.request),
                         latest, prof, run_snapshot_ref=f"{res.snapshot['id']}@v{res.snapshot['version']}")


def test_selection_rechecks_a_changed_snapshot():
    res, _ = run("Gluten-free vegetarian dinner for two, no oven", budget=Budget(max_fetches=20, results_per_query=12))
    assert recs(res)["Stovetop Shakshuka"]["label"] == "eligible"
    h1 = _select(res, "Stovetop Shakshuka", V1)
    # fixture candidates have no Recipe IR: everything else passes, but missing IR blocks the handoff
    assert h1.label == "eligible" and not h1.validation["stale_snapshot"]
    assert h1.eligibility == "blocked" and h1.validation["recipe_ir"] == "unavailable"
    assert [b.constraint_id for b in h1.remaining_blockers] == ["handoff:recipe_ir"]
    h2 = _select(res, "Stovetop Shakshuka", V2)                 # 4 eggs were used since the search
    assert h2.eligibility == "blocked" and h2.validation["stale_snapshot"] and h2.validation["label_changed_on_recheck"]
    assert any(b.dimension == "inventory" for b in h2.remaining_blockers)
    assert all(s.text for s in h2.steps)                         # source-to-step mapping kept even when blocked


def test_unsupported_steps_block_and_stay_in_the_plan():
    snap = load_snapshot(FIX / "kitchens" / "chefbot_real.json")
    res, _ = run("Gluten-free vegetarian dinner for two, no oven", snap=snap, prof=REAL,
                 budget=Budget(max_fetches=20, results_per_query=12))
    assert not res.shortlist                                     # the real robot cannot cook these
    h = _select(res, "Stovetop Shakshuka", snap, REAL)
    assert h.eligibility == "blocked" and h.validation["unsupported_steps"]
    assert len(h.steps) >= 6                                     # nothing dropped to look feasible


def test_handoff_with_extracted_ir_uses_its_edges_and_keeps_unsupported_steps():
    from recipe_agent.llm import gold_replay_interpreter
    snap = load_snapshot(FIX / "kitchens" / "chefbot_sim.json")
    res, _ = run_agent(parse_request("Scrambled eggs for one"), snap, load_profile("chefbot_sim"), FixtureSearch(WEB),
                       FixtureFetcher(WEB), interpreter=gold_replay_interpreter(ROOT))
    r = recs(res)["Soft Scrambled Eggs with Chives"]
    cand = res.candidates[r["candidate_id"]]
    assert cand["ir_status"] == "valid" and cand["edges"]
    h = _select(res, "Soft Scrambled Eggs with Chives", snap, load_profile("chefbot_sim"))
    assert h.dependency_source.startswith("recipe_ir") and not h.validation["cycles"]
    assert h.job and "steps" in h.job and h.job["source"]["skills_profile"] == "chefbot_sim"
    main = [s for s in cand["ir"]["steps"] if not s["optional"]]
    assert len(h.job["steps"]) >= len(main) - 1                  # compile_job keeps unsupported main-path steps


def test_cycle_detection():
    assert find_cycle(["a", "b", "c"], [("a", "b"), ("b", "c")]) == []
    assert sorted(find_cycle(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "b")])) == ["b", "c"]


def test_record_then_replay_reproduces_the_run(tmp_path):
    rec = Recorder(FixtureSearch(WEB), FixtureFetcher(WEB), tmp_path)
    a, _ = run_agent(parse_request("Vegan curry for four"), V1, HOME, rec, rec)
    b, _ = run_agent(parse_request("Vegan curry for four"), V1, HOME, ReplaySearch(tmp_path), ReplayFetcher(tmp_path))
    assert [r["label"] for r in a.recommendations] == [r["label"] for r in b.recommendations]
    assert a.shortlist == b.shortlist


def test_cli_run_and_select_without_robot_imports(tmp_path):
    out = tmp_path / "run"
    py = sys.executable
    subprocess.run([py, "-m", "recipe_agent", "run", "--request", "Gluten-free vegetarian dinner for two, no oven",
                    "--snapshot", str(FIX / "kitchens" / "home_v1.json"), "--out", str(out), "--fetches", "20"],
                   cwd=ROOT, check=True, capture_output=True)
    res = json.loads((out / "result.json").read_text())
    cid = res["shortlist"][0]
    subprocess.run([py, "-m", "recipe_agent", "select", str(out), cid, "--snapshot", str(FIX / "kitchens" / "home_v2.json")],
                   cwd=ROOT, check=True, capture_output=True)
    assert (out / f"handoff_{cid}.json").exists()
    code = ("import sys; sys.path.insert(0, '.'); import recipe_agent.__main__, recipe_agent.server, recipe_agent.evaluate; "
            "bad = [m for m in sys.modules if m == 'chefbot' or m.startswith('chefbot.')]; print(bad); assert not bad")
    subprocess.run([py, "-c", code], cwd=ROOT, check=True)


def test_recipe_ir_gates_an_eligible_handoff():
    """Valid Recipe IR is required: the same eligible recipe is blocked when IR failed or was never run."""
    from recipe_agent.llm import gold_replay_interpreter
    res, _ = run_agent(parse_request("scrambled eggs"), V1, HOME, FixtureSearch(WEB), FixtureFetcher(WEB),
                       interpreter=gold_replay_interpreter(ROOT))
    title = "Soft Scrambled Eggs with Chives"
    assert recs(res)[title]["label"] == "eligible"
    ok = _select(res, title, V1)
    assert ok.eligibility == "eligible" and ok.validation["recipe_ir"] == "valid"
    cid = recs(res)[title]["candidate_id"]
    for status, ir in (("extraction_errors", None), ("invalid", None), (None, None)):
        res.candidates[cid] = {**res.candidates[cid], "ir_status": status, "ir": ir}
        h = _select(res, title, V1)
        assert h.eligibility == "blocked", status
        assert h.validation["recipe_ir"] == ("unavailable" if status is None else f"failed: {status}")
        assert any(b.constraint_id == "handoff:recipe_ir" for b in h.remaining_blockers)
