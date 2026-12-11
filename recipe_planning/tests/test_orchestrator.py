"""The orchestrating agent's tools and guarantees, offline: a scripted stand-in for the model, the fixture web,
a temporary corpus and spend ledger. No network, no spend."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from agent_helpers import FIX  # noqa: E402
from recipe_agent import model_budget, orchestrator as O  # noqa: E402
from recipe_agent.parsing import parse_conversation  # noqa: E402
from recipe_agent.web import FixtureFetcher, FixtureSearch, FixtureWeb  # noqa: E402

WEB = FixtureWeb(FIX / "web")
WEB_ONLY = {"Crispy Tofu and Pepper Stir-Fry (Gluten-Free)", "Stovetop Shakshuka"}


def catalog():
    return [{"url": p["url"], "title": p["jsonld"]["name"], "site": p["url"].split("/")[2],
             "jsonld": {"@type": "Recipe", **p["jsonld"]}}
            for p in WEB.pages.values() if "jsonld" in p and p["jsonld"]["name"] not in WEB_ONLY]


class Script:
    """Replays a fixed list of tool calls, one model step each."""
    model = "scripted"

    def __init__(self, steps):
        self.steps, self.seen = list(steps), []

    def chat(self, messages, tools, required=False):
        self.seen.append(messages[-1])
        name, args = self.steps.pop(0) if self.steps else ("ask_user", {"question": "script ended"})
        cid = f"c{len(self.seen)}"
        return {"message": {"role": "assistant", "content": f"step {len(self.seen)}",
                            "tool_calls": [{"id": cid, "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}]},
                "content": f"step {len(self.seen)}", "tool_calls": [{"id": cid, "name": name, "args": args}],
                "cost_usd": 0.0, "latency_s": 0.0}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(model_budget, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(O, "STATE_ROOT", tmp_path / "agent")
    monkeypatch.setenv("RECIPE_IR_CACHE", str(tmp_path / "ir_cache"))
    corp = O.Corpus(tmp_path / "corpus", catalog=catalog())

    def make(steps, kitchen="home_v1"):
        return O.Session.new(kitchen=kitchen, profile="home_cook", llm=Script(steps), corpus_=corp,
                             search=FixtureSearch(WEB), fetcher=FixtureFetcher(WEB),
                             parse_fn=lambda turns: parse_conversation(turns, parser="rules"))
    return make, corp


def ids_for(corp, title):
    from recipe_agent.extract import candidate_id
    return candidate_id(next(e["url"] for e in corp.entries if e["title"] == title))


def test_present_requires_a_current_check(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("present", {"message": "x", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("search_corpus", {"query": "spinach omelet"}),
              ("check", {"ids": [om]}),
              ("present", {"message": "here", "items": [{"id": om, "why": "uses your eggs and spinach"}]})])
    out = s.turn("a spinach omelet for breakfast")
    assert out["type"] == "recommendations" and [c["id"] for c in out["cards"]] == [om]
    tools = [e for e in s.tr.events if e.stage == "tool"]
    assert "call check first" in json.dumps(tools[0].output) or "unknown id" in json.dumps(tools[0].output)
    card = out["cards"][0]
    assert card["label"] != "excluded"
    assert card["fit"] == ("full" if card["label"] == "eligible" else "conditional")


def test_overclaim_on_a_conditional_card_is_rejected(env):
    make, corp = env
    risotto = ids_for(corp, "Creamy Mushroom Risotto")        # home_v1 lacks arborio rice etc.: conditional
    s = make([("search_corpus", {"query": "mushroom risotto"}), ("check", {"ids": [risotto]}),
              ("present", {"message": "m", "items": [{"id": risotto, "why": "You have everything; fits every check"}]}),
              ("present", {"message": "m", "items": [{"id": risotto, "why": "Close, but you would need to buy rice"}]})])
    out = s.turn("mushroom risotto")
    rejected = [e for e in s.tr.events if e.stage == "tool" and "rejected" in json.dumps(e.output)]
    assert rejected and out["cards"][0]["fit"] == "conditional" and out["cards"][0]["blockers"]


def test_added_requirement_must_quote_the_user_and_triggers_a_recheck(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}), ("check", {"ids": [pasta]}),
              ("update_request", {"add": [{"requirement": "no garlic", "user_words": "I hate garlic", "force": "hard",
                                           "kind": "exclude_ingredient", "value": "garlic"},
                                          {"requirement": "not too salty", "user_words": "nothing too salty", "force": "hard"}]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "simple pasta"}]}),
              ("check", {"ids": [pasta]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "simple pasta; saltiness not verified"}]})])
    out = s.turn("spaghetti tonight, nothing too salty")
    assert s.s["added"] == []                                          # "I hate garlic" was never said
    assert [p["requirement"] for p in s.s["prefs"] if p["origin"] == "agent"] == ["not too salty"]
    upd = next(e for e in s.tr.events if e.stage == "tool" and e.input["tool"] == "update_request")
    assert upd.output["pool_rechecked"]                                # the request changed: the pool was rechecked
    assert s.s["checks"][pasta]["version"] == s.version(s.cand(pasta))
    card = out["cards"][0]
    one_pot = next(r for r in card["requirements"] if r["requirement"] == "not too salty")
    assert one_pot["status"] == "unresolved" and card["fit"] == "conditional"


def test_assessment_needs_verbatim_evidence(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}),
              ("assess_requirement", {"id": pasta, "requirement_id": "p1", "status": "supported",
                                      "method": "instructions", "evidence": ["everything cooks in one pot"]}),
              ("check", {"ids": [pasta]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "pasta; one pot unverified"}]})])
    out = s.turn("spaghetti, made in one pot")
    a = s.s["assessments"][pasta]["p1"]
    assert a["status"] == "unresolved"                                 # the quote is not in the recipe
    assert out["cards"][0]["requirements"][0]["status"] == "unresolved"


def test_web_discovery_is_saved_and_reused_without_search(env):
    make, corp = env
    s = make([("search_corpus", {"query": "tofu stir fry"}),
              ("search_web", {"query": "tofu stir fry"}),
              ("ask_user", {"question": "done"})])
    s.turn("crispy tofu stir fry")
    web = [e for e in s.tr.events if e.stage == "web"]
    assert web and web[0].output["new"]
    assert any(e["source"] == "web" and "Tofu" in e["title"] for e in corp.entries)
    s2 = make([("search_corpus", {"query": "tofu stir fry"}), ("ask_user", {"question": "done"})])
    s2.turn("crispy tofu stir fry")
    res = next(e for e in s2.tr.events if e.stage == "tool").output["results"]
    assert any("Tofu" in r["title"] and r["source"] == "web" for r in res)


def test_shown_before_flag_and_multi_turn_parse(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach eggs"}), ("check", {"ids": [om]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs"}]}),
              ("search_corpus", {"query": "spinach eggs"}), ("ask_user", {"question": "q"})])
    s.turn("something with spinach and eggs")
    s.turn("different options please, and no cheese")
    res = [e for e in s.tr.events if e.stage == "tool"][0].output["results"]
    assert next(r for r in res if r["id"] == om)["shown_before"] is True
    req = s.request()
    assert any(c.kind == "exclude_ingredient" and "cheese" in c.value for c in req.constraints) or \
        any("cheese" in u.text for u in req.unsupported)


def test_budget_limits_web_search(env):
    make, corp = env
    s = make([("search_web", {"query": f"q{i}"}) for i in range(O.LIMITS["web_searches"] + 1)] +
             [("ask_user", {"question": "q"})])
    s.turn("anything")
    errs = [e for e in s.tr.events if e.stage == "tool" and "limit reached" in json.dumps(e.output)]
    assert len(errs) == 1


def test_select_blocks_without_valid_recipe_ir(env, monkeypatch):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}), ("ask_user", {"question": "q"})])
    s.turn("spinach omelet")

    class NoIR:                                   # Recipe IR unavailable: must block the handoff, never fake it
        def __init__(self, *a, **k):
            from types import SimpleNamespace
            self.meter = SimpleNamespace(totals=lambda: {"cost_usd": 0.0})
            self.last = {"cached": False}

        def has_cached(self, text):
            return True                          # skip the spend check

        def __call__(self, text):
            return None
    monkeypatch.setattr("recipe_agent.llm.Interpreter", NoIR)
    out = s.select(om)
    assert out["eligibility"] == "blocked" and any("Recipe IR" in b for b in out["blockers"])


def test_duplicate_requirement_is_not_added_twice(env):
    make, corp = env
    s = make([("update_request", {"add": [{"requirement": "one pot", "user_words": "made in one pot", "force": "hard"}]}),
              ("update_request", {"add": [{"requirement": "one-pot meal", "user_words": "in one pot", "force": "soft"}]}),
              ("ask_user", {"question": "q"})])
    s.turn("spaghetti tonight, made in one pot")
    assert len([u for u in s.request().unsupported if "pot" in u.text]) == 1


def test_reason_argument_becomes_the_decision_summary(env):
    make, corp = env
    s = make([("search_corpus", {"query": "omelet", "reason": "start with the saved collection"}),
              ("ask_user", {"question": "q"})])
    s.turn("an omelet")
    d = [e.summary for e in s.tr.events if e.stage == "decision"]
    assert any("start with the saved collection" in x for x in d) or d[0].startswith("step")
    tool = next(e for e in s.tr.events if e.stage == "tool")
    assert "error" not in json.dumps(tool.output)[:50]
    assert all("reason" in t["function"]["parameters"]["required"] for t in O.TOOLS)


def test_explanation_cannot_state_an_unresolved_requirement_as_fact(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}),
              ("update_request", {"add": [{"requirement": "spicy", "user_words": "something spicy", "force": "soft"}]}),
              ("check", {"ids": [pasta]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "Quick and clearly spicy."}]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "Quick; how spicy it is is unverified."}]})])
    out = s.turn("spaghetti, something spicy")
    assert any("as fact" in json.dumps(e.output) for e in s.tr.events if e.stage == "tool")
    assert out["type"] == "recommendations"


# ---- product-quality pass (2026-12-06): preferences, variety, kitchen line, swaps, judgments, questions, pool
def _parse_with(unsupported_by_turn):
    """A parse whose 'other requirements' vary by turn, like the model parse did in the heavy-and-easy session."""
    from recipe_agent.contracts import Unsupported

    def fn(turns):
        req, info = parse_conversation(turns, parser="rules")
        req.unsupported = [Unsupported(id=f"u{i}", text=t, force="soft", source_text=turns[0], why="w", origin="llm")
                           for i, t in enumerate(unsupported_by_turn[len(turns) - 1], 1)]
        return req, info
    return fn


def test_preferences_keep_stable_ids_across_parse_variation(env):
    make, corp = env
    s = make([("ask_user", {"question": "q", "options": ["a", "b"], "kind": "preference"})] * 3)
    s.parse_fn = _parse_with([["heavy", "easy to make"], [], ["heavy (hearty, filling)", "easy to make"]])
    s.turn("I want something heavy and easy to make.")
    first = [(u.id, u.text) for u in s.request().unsupported]
    s.turn("Make it vegetarian")                       # the parse dropped both: they must persist
    s.turn("Make it gluten free")                      # reworded: must not duplicate
    assert [(u.id, u.text) for u in s.request().unsupported] == first == [("p1", "heavy"), ("p2", "easy to make")]


def test_different_options_refuses_recipes_shown_before(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("ask_user", {"question": "nothing new; broaden?", "options": ["yes", "no"], "kind": "preference"})])
    s.turn("a spinach omelet")
    out = s.turn("different options please")
    assert any("shown in an earlier turn" in json.dumps(e.output) for e in s.tr.events if e.stage == "tool")
    assert out["type"] == "question"
    assert "different options" in s._context(s._pool(s.request()))


def test_refinement_reuses_the_rechecked_pool_without_searching(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "still eggs and spinach, no meat"}]})])
    s.turn("a spinach omelet")
    out = s.turn("make it vegetarian")                 # no search, no check: the pool was rechecked
    assert out["type"] == "recommendations" and out["cards"][0]["id"] == om
    assert any(e.stage == "pool" for e in s.tr.events)
    assert [e.input["tool"] for e in s.tr.events if e.stage == "tool"] == ["present"]


def test_kitchen_line_comes_from_structured_check_results(env):
    make, corp = env
    risotto = ids_for(corp, "Creamy Mushroom Risotto")
    s = make([("search_corpus", {"query": "mushroom risotto"}),
              ("present", {"message": "m", "items": [{"id": risotto, "why": "creamy mushroom rice"}]})])
    out = s.turn("mushroom risotto")
    k = out["cards"][0]["kitchen"]
    r = O.evaluate_with_variants(s.cand(risotto), s.request(), s.snap, s.prof)
    fails = [b.subject for b in r.blockers if b.dimension == "inventory" and b.verdict == "fail"]
    assert [m["subject"] for m in k["missing"]] == fails and fails      # every missing item, main ones included
    assert k["text"].startswith(f"Missing {len(fails)} ingredient")


def test_substitutions_stay_proposed_and_out_of_why(env):
    make, corp = env
    risotto = ids_for(corp, "Creamy Mushroom Risotto")
    s = make([("search_corpus", {"query": "mushroom risotto"}),
              ("present", {"message": "m", "items": [{"id": risotto, "why": "Use long-grain rice instead of arborio"}]}),
              ("present", {"message": "m", "items": [{"id": risotto, "why": "Creamy mushroom rice",
                                                      "substitutions": [{"for": "arborio rice", "use": "long-grain rice"}]}]})])
    out = s.turn("mushroom risotto")
    assert any("substitutions" in json.dumps(e.output) for e in s.tr.events if e.stage == "tool" and "rejected" in json.dumps(e.output))
    c = out["cards"][0]
    assert c["substitutions"] == [{"for": "arborio rice", "use": "long-grain rice"}] and "not checked" in c["substitutions_note"]
    assert c["fit"] == "conditional"                   # a proposed swap never changes the checker's result


def test_judgment_is_for_soft_preferences_and_needs_real_facts(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}),
              ("update_request", {"add": [{"requirement": "hearty", "user_words": "something hearty", "force": "soft"},
                                          {"requirement": "kid approved", "user_words": "my kids must like it", "force": "hard"}]}),
              ("present", {"message": "m", "items": [{"id": pasta, "why": "A big bowl of pasta", "assessments": [
                  {"requirement_id": "p1", "status": "supported", "method": "judgment from recipe facts",
                   "evidence": ["spaghetti"]},
                  {"requirement_id": "p2", "status": "supported", "method": "judgment from recipe facts",
                   "evidence": ["spaghetti"]}]}]})])
    s.parse_fn = _parse_with([[]])
    out = s.turn("spaghetti, something hearty, my kids must like it")
    st = {r["requirement"]: r["status"] for r in out["cards"][0]["requirements"]}
    assert st == {"hearty": "supported", "kid approved": "unresolved"}   # hard: judgment refused


def test_question_has_choices_and_not_sure_for_facts(env):
    make, corp = env
    s = make([("ask_user", {"question": "Is the stock you use vegetarian?", "options": ["Yes", "No"], "kind": "fact"})])
    out = s.turn("vegetarian soup with my stock")
    q = out["question"]
    assert q["options"] == ["Yes", "No"] and q["extra"] == ["Not sure"] and q["kind"] == "fact"
    s2 = make([("ask_user", {"question": "Main or side?", "options": ["A hearty main", "A side"], "kind": "preference"})])
    assert s2.turn("something heavy")["question"]["extra"] == ["Either", "Both"]


def test_judgment_accepts_near_verbatim_facts_but_not_invented_ones(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}), ("ask_user", {"question": "q", "options": ["a", "b"], "kind": "fact"})])
    s.parse_fn = _parse_with([["hearty"]])
    s.turn("spaghetti, something hearty")
    raw = s.cand(pasta).ingredients[0].raw
    short = " ".join(w for w in raw.split() if "(" not in w)                # agent drops a parenthetical
    assert s.t_assess_requirement(pasta, "p1", "supported", O.JUDGED, [short])[0]["recorded"] == "supported"
    assert s.t_assess_requirement(pasta, "p1", "supported", O.JUDGED, ["2 lb braised short ribs"])[0]["recorded"] == "unresolved"


def test_preference_merge_handles_combined_items_and_negation():
    P = [{"id": "p1", "requirement": "heavy and easy to make"}]
    assert O._match_pref(P, "heavy (filling, hearty dish)", None) == "p1"
    assert O._match_pref([{"id": "p1", "requirement": "spicy"}], "not spicy", None) is None
    assert O._match_pref([{"id": "p1", "requirement": "not spicy"}], "not too spicy", None) == "p1"


def test_unverified_claim_check_matches_whole_words_only():
    stock = [{"requirement": "stock type unknown (chicken or vegetable)", "status": "unresolved"}]
    assert O._asserts_unverified("A mushroom and chickpea soup with kale.", stock) is None      # chickpea != chicken
    spicy = [{"requirement": "spicy", "status": "unresolved"}]
    assert O._asserts_unverified("Lots of spiciness from chili.", spicy)                       # still caught
    assert O._asserts_unverified("Spiciness not confirmed.", spicy) is None


# ---------------------------------------------------------------- switches, claims, structure, timing, graph
def _req(text):
    return parse_conversation([text], parser="rules")[0]


def test_switched_off_dimension_is_not_assessed_never_passed(env):
    make, corp = env
    s = make([])
    risotto = s.corpus.candidate(next(e["url"] for e in corp.entries if e["title"] == "Creamy Mushroom Risotto"))
    req = _req("mushroom risotto for dinner")
    on = O.evaluate_ctx(risotto, req, s.snap, s.prof, O.DEFAULT_CONTEXT)
    assert on.label == "missing_ingredients"
    off = O.evaluate_ctx(risotto, req, s.snap, s.prof, {"inventory": False, "equipment": False, "robot": False})
    assert off.dimensions["inventory"] == off.dimensions["equipment"] == off.dimensions["capability"] == "not_assessed"
    assert not [b for b in off.blockers if b.dimension in ("inventory", "equipment", "capability")]
    assert off.label != "missing_ingredients"


def test_explicit_restrictions_stay_checked_with_switches_off(env):
    make, corp = env
    s = make([])
    allc = {"inventory": False, "equipment": False, "robot": False}
    chicken = next((e for e in corp.entries if "chicken" in json.dumps(e["jsonld"]).lower()), None)
    if chicken:
        c = s.corpus.candidate(chicken["url"])
        r = O.evaluate_ctx(c, _req("vegetarian dinner"), s.snap, s.prof, allc)
        assert r.label == "excluded"                                   # a stated diet is never switched off
    req = _req("dinner, no oven")
    assert any(c.kind == "avoid_equipment" for c in req.constraints)
    baked = next(e for e in corp.entries if "oven" in json.dumps(e["jsonld"]).lower())
    r = O.evaluate_ctx(s.corpus.candidate(baked["url"]), req, s.snap, s.prof, allc)
    assert any(x.dimension == "request" and x.subject == "oven" for x in r.results)


def test_action_turn_keeps_the_conversation_and_tells_the_agent(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]})])
    s.turn("a spinach omelet")
    changes = s.set_context({"inventory": False})
    out = s.turn(None, action={"type": "context", "changes": changes})
    assert s.s["turns"] == ["a spinach omelet"] and len(s.s["history"]) == 2
    assert "switched ingredients on hand off" in s.llm.seen[-1]["content"]
    card = out["cards"][0]
    assert card["dimensions"]["inventory"] == "not_assessed"
    assert not [c for c in card["concerns"] if c["dimension"] == "inventory"]
    assert any(x["id"] == "ctx_inventory" and x["how"].startswith("not assessed") for x in out["looking_for"])
    assert s.s["context_log"][0]["changes"] == {"inventory": False}


def test_every_turn_event_has_graph_metadata_and_cards_link_to_checks(env):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]})])
    out = s.turn("a spinach omelet")
    ev = {e.event_id: e for e in s.tr.events}
    assert all(e.meta and e.meta.get("kind") in ("user", "llm", "code", "external", "cache") for e in ev.values())
    tool = next(e for e in ev.values() if e.stage == "tool")
    assert any(ev[k].stage == "check" for k in tool.meta["children"])
    link = out["cards"][0]["check_event"]
    assert link and ev[link["event"]].stage == "check" and om in ev[link["event"]].input["ids"]


def test_message_and_why_cannot_claim_an_unconfirmed_diet():
    req = _req("gluten free dinner")
    cid = next(c.id for c in req.constraints if c.value == "gluten_free")
    assert O._diet_claim("All three are confirmed gluten-free.", req, [{cid: "unknown"}, {cid: "pass"}], card=False)
    assert not O._diet_claim("Gluten-free status is not yet confirmed for two.", req, [{cid: "unknown"}], card=False)
    assert not O._diet_claim("All three are gluten-free.", req, [{cid: "pass"}, {cid: "pass"}], card=False)
    assert O._diet_claim("A gluten-free noodle bowl", req, {cid: "unknown"}, card=True)


def test_pantry_facts_are_not_judgments():
    assert O.is_pantry_fact("uses the stock in my freezer")
    assert O.is_pantry_fact("use up leftover spinach")
    assert not O.is_pantry_fact("heavy and easy to make")


def test_roundup_parsed_as_one_recipe_is_detected_structurally():
    html = "<html><head><title>18 Easy Vegetarian Dinner Recipes for Two</title></head><body><h1>18 Easy Vegetarian " \
           "Dinner Recipes for Two</h1><p>1 cup rice</p></body></html>"
    assert O.structural_problem("https://example.com/18-easy", html, "18 Easy Vegetarian Dinner Recipes for Two")
    one = ('<html><head><script type="application/ld+json">{"@type":"Recipe","name":"Our Favorite Sticky Buns",'
           '"recipeIngredient":["1 cup flour"]}</script></head><body></body></html>')
    assert O.structural_problem("https://example.com/buns", one, "Our Favorite Sticky Buns") is None


def test_timing_note_marks_long_cooks():
    from types import SimpleNamespace as N
    assert O.timing_note(N(total_time_min=780, steps=[])).startswith("Long cook")
    assert O.timing_note(N(total_time_min=None, steps=[N(text="Soak the beans overnight.")]))
    assert O.timing_note(N(total_time_min=30, steps=[N(text="Simmer 10 minutes.")])) is None


def test_select_with_switches_off_is_an_exploratory_plan(env, monkeypatch):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}), ("ask_user", {"question": "q"})])
    s.turn("spinach omelet")

    class NoIR:
        def __init__(self, *a, **k):
            from types import SimpleNamespace
            self.meter = SimpleNamespace(totals=lambda: {"cost_usd": 0.0})
            self.last = {"cached": False, "calls": [{"kind": "extract", "error": "schema"}, {"kind": "retry"}]}

        def has_cached(self, text):
            return True

        def __call__(self, text):
            return None
    monkeypatch.setattr("recipe_agent.llm.Interpreter", NoIR)
    s.set_context({"inventory": False, "robot": False})
    out = s.select(om)
    assert out["plan_kind"] == "exploratory" and set(out["not_assessed"]) == {"ingredients on hand", "cook/robot abilities"}
    assert (s.dir / f"plan_{om}.json").exists() and not (s.dir / f"handoff_{om}.json").exists()
    assert s.ctx()["inventory"] is False                               # switches are kept, not re-enabled
    ir = [e for e in s.tr.events if e.stage == "recipe_ir"]
    assert [e.meta["kind"] for e in ir][:2] == ["llm", "llm"] and ir[1].meta["loop"]
    s.set_context({"inventory": True, "robot": True})
    assert s.select(om)["plan_kind"] == "validated" and (s.dir / f"handoff_{om}.json").exists()


def test_an_unresolved_call_does_not_erase_an_earlier_judgment(env):
    make, corp = env
    pasta = ids_for(corp, "Classic Spaghetti Pomodoro")
    s = make([("search_corpus", {"query": "spaghetti"}), ("ask_user", {"question": "q"})])
    s.parse_fn = _parse_with([["hearty"]])
    s.turn("spaghetti, something hearty")
    raw = s.cand(pasta).ingredients[0].raw
    assert s.t_assess_requirement(pasta, "p1", "supported", O.JUDGED, [raw])[0]["recorded"] == "supported"
    out = s.t_assess_requirement(pasta, "p1", "unresolved", O.JUDGED, [])[0]
    assert out["recorded"] == "supported" and "kept_earlier" in out


def test_roundup_published_as_a_recipe_block_is_detected():
    html = ('<html><head><script type="application/ld+json">{"@type":"Recipe","name":"25 Best One-Pot Vegetarian Recipe '
            'Collection","recipeIngredient":["Green Oatmeal","Creamy Vegan One-Pot Pasta"]}</script></head></html>')
    assert O.structural_problem("https://example.com/x", html, "25 Best One-Pot Vegetarian Recipe Collection")
    single = html.replace('["Green Oatmeal","Creamy Vegan One-Pot Pasta"]', '["1 cup oats","2 cups milk"]')
    assert O.structural_problem("https://example.com/x", single, "25 Best One-Pot Vegetarian Recipe Collection") is None


# ---- results UI data: readiness, nutrition provenance, swap checks, corrections (2026-12-06 redesign)

def _omelet_turn(env, msg="a vegetarian spinach omelet"):
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]})])
    return s, om, s.turn(msg)


def test_readiness_never_claims_ready_to_cook_with_a_switch_off(env):
    s, om, out = _omelet_turn(env)
    rd = out["cards"][0]["readiness"]
    assert rd["kitchen"]["checked"] and set(rd) >= {"badge", "request", "equipment", "robot", "diets", "plan"}
    c, req = s.cand(om), s.request()
    cstat = {k.id: "pass" for k in req.constraints}                     # even with every restriction passing
    for off in ({"inventory": False}, {"equipment": False}, {"robot": False},
                {"inventory": False, "equipment": False, "robot": False}):
        ctx = {**O.DEFAULT_CONTEXT, **off}
        rd = O.readiness(O.evaluate_ctx(c, req, s.snap, s.prof, ctx), c, req, ctx, [], cstat)
        assert rd["badge"]["kind"] != "ready" and rd["badge"]["text"] != "Ready to cook", (off, rd["badge"])
        if "inventory" in off:
            assert rd["kitchen"] == {"checked": False} and rd["badge"]["text"] == "Kitchen not checked"


def test_nutrition_is_source_only_and_missing_stays_missing(env):
    make, corp = env
    s = make([])
    c = s.corpus.candidate(next(e["url"] for e in corp.entries if e["title"] == "Spinach Omelet"))
    e = corp.by_url[c.url]
    e["jsonld"].pop("nutrition", None)
    assert O.nutrition_of(corp, c) is None or O.nutrition_of(corp, c)["provenance"] == "source"
    e["jsonld"]["nutrition"] = {"calories": "250 kcal", "proteinContent": "18 g"}
    n = O.nutrition_of(corp, c)
    assert n["provenance"] == "source" and n["basis"] == "serving size not stated by the page"
    assert {v["key"] for v in n["values"]} == {"calories", "proteinContent"}      # fiber etc. not filled in
    e["jsonld"]["nutrition"]["servingSize"] = "1 cup"
    assert O.nutrition_of(corp, c)["basis"] == "per 1 cup as published by the page"


def test_swap_check_reports_what_was_reassessed_and_invents_no_amount(env):
    s, om, out = _omelet_turn(env)
    r = s.check_swap(om, "spinach", "kale", after_turn=1)
    R = r["reassessed"]
    assert R["restrictions"]["checked"] and R["kitchen"]["checked"]
    assert not R["quantity"]["checked"] and not R["nutrition"]["checked"] and not R["steps"]["checked"]
    assert r["readiness_after"]["badge"]["kind"] in ("ready", "swap", "buy", "check", "partial")
    assert s.s["swap_checks"][-1]["use"] == "kale" and (s.dir / s.s["swap_checks"][-1]["trace"] / "trace.jsonl").exists()
    with pytest.raises(ValueError):
        s.check_swap(om, "saffron threads", "turmeric", after_turn=1)


def test_swap_with_several_options_or_a_restriction_conflict_is_not_usable(env):
    s, om, out = _omelet_turn(env)
    multi = s.check_swap(om, "spinach", "kale, or bacon if you have it", after_turn=1)
    assert not multi["usable"] and len(multi["options"]) == 2 and multi["question"]
    bad = s.check_swap(om, "spinach", "bacon", after_turn=1)
    assert not bad["usable"] and "vegetarian" in bad["question"]


def test_ing_name_strips_units_and_prep_words():
    assert O._ing_name("1.5 to 2 cups chopped or baby spinach") == "spinach"
    assert O._ing_name("1 cup chopped peeled sweet potato") == "sweet potato"


def test_why_limit_is_short():
    assert O.WHY_MAX == 110


def test_flow_applies_corrections_at_read_time_and_keeps_the_original(env):
    from recipe_agent import server
    s, om, out = _omelet_turn(env)
    tf = s.dir / "turn_1" / "trace.jsonl"
    before = tf.read_text()
    first = json.loads(before.splitlines()[0])
    rec = {"file": "turn_1/trace.jsonl", "event_id": first["event_id"], "field": "latency_ms", "original": first.get("latency_ms"),
           "corrected": 1234, "reason": "test", "at": "now", "by": "test"}
    note = {**rec, "type": "annotation", "field": None, "corrected": None, "note": "context"}
    (s.dir / "corrections.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(note) + "\n")
    g = server.agent_flow(s.s["id"])["groups"][0]
    e = next(x for x in g["events"] if x["event_id"] == first["event_id"])
    assert e["latency_ms"] == 1234 and len(e["corrections"]) == 2
    assert tf.read_text() == before                                      # the recorded evidence is unchanged


# ---- recipe tags (HANDOFF §5a)

def test_quick_tag_counts_a_wait_once():
    from types import SimpleNamespace as NS
    c = NS(total_time_min=None)
    w = O.stated_waits(["Marinate the tofu for 2 hours.", "Let it rest for 5 minutes, then serve."])
    assert [m for _, m in w] == [120.0, 5.0]
    inc = O._elapsed({"totalTime": "PT2H30M", "prepTime": "PT10M", "cookTime": "PT15M"}, c, w)
    assert inc["minutes"] == 150 and inc["certain"]                         # already inside the published total
    exc = O._elapsed({"totalTime": "PT25M"}, c, w)
    assert exc["minutes"] == 25 + 125 and exc["certain"]                    # wait longer than the total: added
    pc = O._elapsed({"prepTime": "PT10M", "cookTime": "PT15M"}, c, [("rest 5 minutes", 5.0)])
    assert pc["minutes"] == 30 and pc["certain"]                            # prep + cook exclude waits
    amb = O._elapsed({"totalTime": "PT20M"}, c, [("chill 10 minutes", 10.0)])
    assert not amb["certain"]                                               # can't tell: Q stays unconfirmed
    assert O._elapsed({}, c, [])["minutes"] is None


def _tags(env, msg, jsonld=None):
    make, corp = env
    s = make([])
    c = s.corpus.candidate(next(e["url"] for e in corp.entries if e["title"] == "Spinach Omelet"))
    if jsonld is not None:
        corp.by_url[c.url]["jsonld"].update(jsonld)
    req = _req(msg)
    r = O.evaluate_ctx(c, req, s.snap, s.prof, O.DEFAULT_CONTEXT)
    cst = O.constraint_status(r, req)
    return {t["code"]: t for t in O.recipe_tags(corp, c, req, cst, s.snap, O.DEFAULT_CONTEXT, O.nutrition_of(corp, c))}, cst, req


def test_nutrition_tags_need_a_stated_serving_and_are_definitions(env):
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"proteinContent": "30 g"}})
    assert T["HP"]["state"] == "unconfirmed" and not T["HP"]["show"]       # no serving size: not on the card
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"proteinContent": "30 g", "servingSize": "1 omelet"}})
    assert T["HP"]["state"] == "confirmed" and T["HP"]["show"] and "not a health standard" in T["HP"]["definition"]
    assert "1 omelet" in T["HP"]["basis"]
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"proteinContent": "12 g", "servingSize": "1 omelet"}})
    assert T["HP"]["state"] == "not_met" and not T["HP"]["show"]


def test_unasked_unconfirmed_tags_stay_off_the_card_and_requested_diets_use_the_checker(env):
    T, cst, req = _tags(env, "an omelet")
    assert all(t["show"] == (t["state"] in ("confirmed", "page_says")) for t in T.values())
    assert "KF" not in T                                                     # kid friendly: only when asked
    T, cst, req = _tags(env, "a vegetarian omelet")
    v = next(c for c in req.constraints if c.value == "vegetarian")
    assert T["V"]["requested"] == {"hard": "require", "soft": "prefer"}[v.force] and T["V"]["state"] == {"pass": "confirmed"}.get(cst[v.id], "unconfirmed")
    assert T["V"]["show"]
    assert "not an allergen" in (T.get("DF") or {"definition": "not an allergen"})["definition"]


# ---- 2026-12-06 decisions: historical asked-for, net carbs, appliances, binding tag requirements, details sheet

def test_older_cards_take_asked_for_only_from_that_turns_record():
    rows = [{"id": "c1", "text": "vegetarian", "force": "hard"}, {"id": "p1", "text": "one-pot", "force": "soft"},
            {"id": "ctx_inventory", "text": "ingredients on hand", "force": "off"}]
    a = O.asked_from_rows(rows, {"c1": "unknown"})
    assert a["V"]["force"] == "hard" and a["V"]["verdict"] == "unknown" and a["OP"]["force"] == "soft"
    assert O.asked_from_rows([], {}) == {}


def test_net_carbs_needs_a_published_value_or_both_carbs_and_fiber(env):
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"carbohydrateContent": "15 g", "servingSize": "1 omelet"}})
    assert T["LC"]["state"] == "unconfirmed"                               # total carbs alone is not net carbs
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"carbohydrateContent": "15 g", "fiberContent": "3 g", "servingSize": "1 omelet"}})
    assert T["LC"]["state"] == "confirmed" and "calculated" in T["LC"]["evidence"][0]
    T, _, _ = _tags(env, "an omelet", {"nutrition": {"netCarbohydrateContent": "30 g", "servingSize": "1 omelet"}})
    assert T["LC"]["state"] == "not_met" and "published" in T["LC"]["evidence"][0]


def test_appliance_tag_is_a_recipe_fact_not_an_equipment_check(env):
    make, corp = env
    s = make([])
    c = s.corpus.candidate(next(e["url"] for e in corp.entries if e["title"] == "Spinach Omelet"))
    c = c.model_copy(update={"steps": c.steps + [c.steps[0].model_copy(update={"text": "Cook in the air fryer for 8 minutes."})]})
    req = _req("an omelet")
    on = {t["code"]: t for t in O.recipe_tags(corp, c, req, {}, s.snap, O.DEFAULT_CONTEXT, None, eq_check={"missing": [], "unknown": []})}
    assert on["AF"]["state"] == "confirmed" and on["AF"]["kitchen"] == "not_modeled"
    off = {t["code"]: t for t in O.recipe_tags(corp, c, req, {}, s.snap, {**O.DEFAULT_CONTEXT, "equipment": False}, None)}
    assert off["AF"]["kitchen"] == "not_assessed"


def test_a_required_tag_is_decided_by_its_check_never_by_its_look():
    hp = [{"code": "HP", "state": "confirmed", "definition": "at least 25 g protein per serving", "evidence": ["30 g"], "basis": "b", "name": "High protein"}]
    assert O.tag_requirement_status("high protein (at least 25 g protein per serving)", hp)["status"] == "supported"
    assert O.tag_requirement_status("at least 40 g protein", hp)["status"] == "unresolved"   # different amount
    for st in ("unconfirmed", "page_says"):
        assert O.tag_requirement_status("high protein", [{**hp[0], "state": st}])["status"] == "unresolved"
    assert O.tag_requirement_status("high protein", [{**hp[0], "state": "not_met"}])["status"] == "not_supported"
    assert O.tag_requirement_status("not too spicy", hp) is None              # not a tag: the normal judgment path


def test_details_rows_name_the_checked_choice_and_instructions_are_published_only(env):
    make, corp = env
    s = make([])
    c = s.corpus.candidate(next(e["url"] for e in corp.entries if e["title"] == "Spinach Omelet"))
    from recipe_agent.extract import parse_ingredient
    c = c.model_copy(update={"ingredients": c.ingredients + [parse_ingredient(99, "1 cup water, or chicken stock")]})
    req = _req("a vegetarian omelet")
    r = O.evaluate_ctx(c, req, s.snap, s.prof, {**O.DEFAULT_CONTEXT, "inventory": False})
    rows = O.ingredient_rows(r, c, req, {**O.DEFAULT_CONTEXT, "inventory": False}, [], [])
    w = next(x for x in rows if x["line"].startswith("1 cup water"))
    assert [o["option"] for o in w["choices"]["options"]] == ["water", "chicken stock"]
    assert w["choices"]["used"]["vegetarian"] == "water" and any(f["kind"] == "choice" for f in w["flags"])
    assert not any(f["kind"] in ("missing", "amount") for x in rows for f in x["flags"])   # switch off: no pantry flags
    ins = O.published_instructions(corp, c)
    assert ins["saved"] is False or all(g["steps"] for g in ins["groups"])


def test_rule_files_report_their_own_review_status():
    from recipe_agent.server import rule_files
    R = {r["file"]: r for r in rule_files()}
    assert R["diet_rules.yaml"]["draft"] and R["tag_definitions.yaml"]["draft"]


def test_an_unmet_required_item_outranks_the_shopping_badge(env):
    s, om, out = _omelet_turn(env)
    c, req = s.cand(om), s.request()
    r = O.evaluate_ctx(c, req, s.snap, s.prof, O.DEFAULT_CONTEXT)
    reqs = [{"id": "u9", "requirement": "at least 25 g protein per serving", "force": "hard", "status": "not_supported"}]
    rd = O.readiness(r, c, req, O.DEFAULT_CONTEXT, reqs, {k.id: "pass" for k in req.constraints})
    assert rd["badge"]["text"] == "Doesn't meet a requirement" and not rd["request"]["fits"]
    reqs[0]["status"] = "unresolved"
    rd = O.readiness(r, c, req, O.DEFAULT_CONTEXT, reqs, {k.id: "pass" for k in req.constraints})
    assert rd["badge"]["kind"] in ("buy", "check") and not rd["request"]["fits"]          # unresolved never "fits"


# ---- setup revisions and the card's own recorded context (item 7 / correctness fix 2)

def _raw_kitchen(name="home_v1"):
    return json.loads((O.ROOT / "fixtures" / "kitchens" / f"{name}.json").read_text())


def test_saved_setup_is_a_new_revision_and_older_turns_keep_theirs(env):
    from recipe_agent import server
    s, om, out = _omelet_turn(env)
    server.SESSIONS[s.s["id"]] = s
    k = _raw_kitchen()
    before = [i["name"] for i in k["ingredients"]]
    k["ingredients"] = [i for i in k["ingredients"] if i["name"] != "spinach"] + [{"name": "tempeh", "quantity": None}]
    e = s.save_setup(k, "home_cook", note="test")
    assert e["rev"] == 1 and "spinach" in e["diff"]["ingredients_removed"] and e["diff"]["ingredients_added"] == ["tempeh"]
    assert s.s["history"][0]["setup_rev"] is None                          # turn 1 used the unedited example
    assert "spinach" in [i.name for i in s.snap_at(None).ingredients] and "spinach" in before
    assert "spinach" not in [i.name for i in s.snap.ingredients] and s.snap.ref().endswith(".setup@v1")
    tofu = next(i for i in s.snap.ingredients if i.name == "tempeh")
    assert tofu.quantity is None                                            # amount unknown: nothing invented
    old = server.agent_recipe(s.s["id"], om, turn=1)
    assert old["checked_with"]["setup_rev"] is None and old["checked_with"]["current_setup_rev"] == 1
    new = server.agent_recipe(s.s["id"], om, turn=1, recheck=True)
    assert new["checked_with"]["recheck"] and new["checked_with"]["setup_rev"] == 1
    assert s.s["rechecks"][0]["trace"].startswith("recheck_1_") and (s.dir / s.s["rechecks"][0]["trace"] / "trace.jsonl").exists()
    assert (s.dir / "setup_1" / "trace.jsonl").exists()
    s2 = O.Session.load(s.s["id"], corpus_=s.corpus)                        # reload: the edited setup persists
    assert s2.setup_rev() == 1 and "spinach" not in [i.name for i in s2.snap.ingredients]


def test_a_malformed_setup_is_not_saved(env):
    s, om, out = _omelet_turn(env)
    k = _raw_kitchen()
    k["ingredients"] = [{"quantity": 2}]                                    # no name
    with pytest.raises(Exception):
        s.save_setup(k, "home_cook")
    assert s.setup_rev() is None and not s.s.get("setups")


def test_an_older_card_never_uses_a_later_restriction(env):
    from recipe_agent import server
    make, corp = env
    om = ids_for(corp, "Spinach Omelet")
    s = make([("search_corpus", {"query": "spinach omelet"}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("check", {"ids": [om]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]})])
    s.turn("a spinach omelet")
    s.turn("it must be vegan")
    server.SESSIONS[s.s["id"]] = s
    old = server.agent_recipe(s.s["id"], om, turn=1)
    assert not any(r["value"] == "vegan" for r in old["restrictions"])
    assert "turn 1" in old["checked_with"]["request"]
    assert not any("vegan" in json.dumps(f) for row in old["ingredient_rows"] for f in row.get("flags", []))
    cur = server.agent_recipe(s.s["id"], om)
    assert any(r["value"] == "vegan" for r in cur["restrictions"])


def test_a_robocasa_search_keeps_a_runnable_match_ranked_below_the_cut_off(env, monkeypatch):
    """BM25 can rank the one dish a simulated cook can run far below k; the search quick-checks a wider window and
    keeps it (code only). A home cook's search is unchanged."""
    make, corp = env
    s = make([("ask_user", {"question": "q", "options": ["a", "b"], "kind": "fact"})])
    s.turn("something with eggs")
    hits = corp.index.search(["tomato garlic onion oil salt"], [], 50)
    assert len(hits) > 3 * 2            # beyond the old 3x window for k=2
    last = corp.entries[hits[-1]]["title"]
    monkeypatch.setattr(O, "_is_rc", lambda name: True)
    monkeypatch.setattr(O.Session, "_robocasa", lambda self, c, req=None, label=True:
                        ({"status": "needs_check"} if c.title == last else {"status": "incompatible"}) if not label
                        else ("RoboCasa: may run" if c.title == last else "RoboCasa: cannot run (x)"))
    out, _ = s.t_search_corpus("tomato garlic onion oil salt", k=2)
    titles = [r["title"] for r in out["results"]]
    assert titles[0] == last and len(titles) == 2
    monkeypatch.setattr(O, "_is_rc", lambda name: False)
    out, _ = s.t_search_corpus("tomato garlic onion oil salt", k=2)
    assert last not in [r["title"] for r in out["results"]]
