"""Catalog cleanup + merge against an open conversation, offline: temp catalog, fixture web, scripted model.
Checks that the merge keeps the conversation's state and shown cards, that the next search in the SAME process sees
merged recipes, that dedup is by URL/content (not title), and that every catalog writer uses the same file lock."""
import fcntl
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_orchestrator import Script, catalog  # noqa: E402
from agent_helpers import FIX  # noqa: E402
from recipe_agent import catalog as C, catalog_expand as X, model_budget, orchestrator as O  # noqa: E402
from recipe_agent.extract import candidate_id  # noqa: E402
from recipe_agent.parsing import parse_conversation  # noqa: E402
from recipe_agent.web import FixtureFetcher, FixtureSearch, FixtureWeb  # noqa: E402

WEB = FixtureWeb(FIX / "web")
STAGED_TITLES = {"Weeknight Beef Tacos", "Black Bean Tacos with Corn Tortillas", "Lemon Herb Roast Chicken"}


def _jl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


@pytest.fixture
def world(tmp_path, monkeypatch):
    cat = tmp_path / "catalog"
    cat.mkdir()
    for mod, name, val in [(C, "CAT", cat), (C, "ENTRIES", cat / "entries.jsonl"), (C, "WRITE_LOCK", cat / ".write.lock"),
                           (X, "CAT", cat), (X, "ENTRIES", cat / "entries.jsonl"), (X, "TRIED", cat / "tried.json"),
                           (X, "QUARANTINE", cat / "quarantine.jsonl"), (X, "AUDIT", cat / "audit.jsonl"),
                           (X, "ROOT", tmp_path), (X, "DISCOVERED", tmp_path / "corpus" / "discovered.jsonl"),
                           (O, "ENTRIES", cat / "entries.jsonl"), (O, "STATE_ROOT", tmp_path / "agent"),
                           (model_budget, "LEDGER", tmp_path / "ledger.jsonl")]:
        monkeypatch.setattr(mod, name, val)
    monkeypatch.setenv("RECIPE_IR_CACHE", str(tmp_path / "ir_cache"))
    rows = [dict(e, sha256="s-" + e["url"]) for e in catalog()]
    live = [e for e in rows if e["title"] not in STAGED_TITLES]
    omelet = next(e for e in live if e["title"] == "Spinach Omelet")
    frittata = next(e for e in live if e["title"] == "Spinach and Cheddar Frittata")
    roundup = {"url": "https://recipes.fixture.test/easy-weeknight-dinners/", "site": "recipes.fixture.test",
               "title": "Easy Weeknight Dinner Recipes", "sha256": "r",
               "jsonld": {"@type": "Recipe", "name": "Easy Weeknight Dinner Recipes",
                          "recipeIngredient": ["Weeknight Beef Tacos", "Spinach Omelet"],
                          "recipeInstructions": ["Select the recipes you want to make from the list above."]}}
    (cat / "entries.jsonl").write_text(_jl(live[:5] + [omelet] + live[5:] + [roundup]))   # omelet line twice
    (cat / "tried.json").write_text("[]")
    staging = tmp_path / "staging"
    staging.mkdir()
    same_title = {"url": "https://other.fixture.test/spinach-omelet", "site": "other.fixture.test", "title": "Spinach Omelet",
                  "jsonld": {"@type": "Recipe", "name": "Spinach Omelet", "recipeIngredient": ["3 egg whites", "1 cup kale"],
                             "recipeInstructions": ["Whisk.", "Cook in a nonstick pan."]}}
    same_content = dict(frittata, url="https://mirror.fixture.test/frittata", site="mirror.fixture.test")
    staged = [e for e in rows if e["title"] in STAGED_TITLES] + [dict(omelet), same_title, same_content]
    (staging / "entries.jsonl").write_text(_jl(staged))
    (staging / "attempts.jsonl").write_text(_jl([{"url": e["url"], "outcome": "saved"} for e in staged]))
    corp = O.Corpus(tmp_path / "corpus")            # follows the (temp) live catalog, like the server's corpus

    def make(steps):
        return O.Session.new(kitchen="home_v1", profile="home_cook", llm=Script(steps), corpus_=corp,
                             search=FixtureSearch(WEB), fetcher=FixtureFetcher(WEB),
                             parse_fn=lambda turns: parse_conversation(turns, parser="rules"))
    return make, corp, staging, roundup, omelet


def _results(s):
    return [e for e in s.tr.events if e.stage == "tool" and "results" in (e.output or {})][-1].output["results"]


def test_merge_keeps_an_open_conversation_and_new_recipes_are_searchable(world):
    make, corp, staging, roundup, omelet = world
    om = candidate_id(omelet["url"])
    s = make([("search_corpus", {"query": "spinach omelet"}), ("check", {"ids": [om]}),
              ("present", {"message": "m", "items": [{"id": om, "why": "eggs and spinach"}]}),
              ("search_corpus", {"query": "beef tacos"}), ("ask_user", {"question": "q"})])
    s.turn("spinach omelet please")
    shown_before = list(s.s["shown"])
    state_before = json.loads((s.dir / "state.json").read_text())
    assert om in shown_before
    n_before = len(corp.entries)

    X.cleanup([roundup["url"]], "confirmed roundup")
    res = X.merge(staging)

    # counts: 1 duplicate line dropped, 1 quarantined, 3 new + the same-title-different-recipe added
    assert res["added"] == 4
    assert sorted(d["why"].split(" ")[0] for d in res["duplicates"]) == ["URL", "same"]
    live = [json.loads(l) for l in X.ENTRIES.read_text().splitlines()]
    assert len(live) == len({X.norm(e["url"]) for e in live}) == res["live_after"]
    assert sum(e["title"] == "Spinach Omelet" for e in live) == 2          # same title, different recipe: kept
    assert roundup["url"] not in {e["url"] for e in live}
    q = [json.loads(l) for l in X.QUARANTINE.read_text().splitlines()]
    assert q[0]["entry"]["title"] == roundup["title"]
    audit = [json.loads(l)["action"] for l in X.AUDIT.read_text().splitlines()]
    assert sorted(audit[:2]) == ["drop_duplicate_url", "quarantine"] and audit[2] == "merge"

    # the open conversation: state untouched by the merge, earlier entries still loaded, ids stable
    assert json.loads((s.dir / "state.json").read_text()) == state_before
    assert corp.by_url[omelet["url"]] and corp.by_url[roundup["url"]]       # append-only in a running process
    # next turn, same process, no restart: the merged tacos are found; the shown omelet is still marked shown
    s.llm = Script([("search_corpus", {"query": "beef tacos"}), ("search_corpus", {"query": "spinach omelet"}),
                    ("ask_user", {"question": "q"})])
    s.turn("actually, tacos? or that omelet again")
    tool = [e.output for e in s.tr.events if e.stage == "tool" and "results" in (e.output or {})]
    assert any(r["title"] == "Weeknight Beef Tacos" for r in tool[0]["results"])
    assert next(r for r in tool[1]["results"] if r["id"] == om)["shown_before"] is True
    assert len(corp.entries) == n_before + 4
    assert s.s["shown"][:len(shown_before)] == shown_before
    # a restored conversation (as /chat#<sid> after a reload) still has its shown cards
    assert O.Session.load(s.s["id"]).s["shown"][:len(shown_before)] == shown_before


def test_catalog_writers_share_one_file_lock(world):
    """Chat discovery writes and the merge both block on catalog/.write.lock (a cross-process flock)."""
    make, corp, staging, *_ = world
    got = []
    with C.WRITE_LOCK.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)                    # an outside process holding the writer lock
        t1 = threading.Thread(target=lambda: (X.merge(staging), got.append("merge")))
        cand = corp.candidate(next(iter(corp.by_url)))
        t2 = threading.Thread(target=lambda: (corp.add_discovery("https://new.fixture.test/x", "<html></html>", cand, "q"),
                                              got.append("discovery")))
        t1.start(), t2.start()
        t1.join(0.5), t2.join(0.5)
        assert got == []                                 # both wait for the lock
        fcntl.flock(f, fcntl.LOCK_UN)
    t1.join(5), t2.join(5)
    assert sorted(got) == ["discovery", "merge"]
