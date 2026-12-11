"""Recipe IR findings feed the recovery loop (offline, fake extractor, temporary spend ledger)."""
from types import SimpleNamespace

from agent_helpers import FIX, HOME, ROOT  # noqa: F401
from recipe_agent import model_budget
from recipe_agent.agent import Budget, run_agent
from recipe_agent.llm import gold_replay_interpreter
from recipe_agent.request import parse_request
from recipe_agent.snapshot import load_snapshot
from recipe_agent.web import FixtureFetcher, FixtureSearch, FixtureWeb

WEB = FixtureWeb(FIX / "web")
V1 = load_snapshot(FIX / "kitchens" / "home_v1.json")


class FakeIR:
    """Fails every page except those the gold replay knows (no network, zero cost)."""
    model = "fake-ir"

    def __init__(self, fail_titles=None):
        self.meter = SimpleNamespace(totals=lambda: {"cost_usd": 0.0, "calls": 1})
        self.gold = gold_replay_interpreter(ROOT)
        self.fail = fail_titles

    def __call__(self, text):
        title = text.strip().splitlines()[0].strip() if text.strip() else ""
        if self.fail is None or title in self.fail:
            return SimpleNamespace(status="extraction_errors", recipe=None, edges=[], unresolved=[],
                                   extraction_errors=[SimpleNamespace(code="fake", message="forced failure")])
        return self.gold(text)


def _run(text, factory, **b):
    return run_agent(parse_request(text), V1, HOME, FixtureSearch(WEB), FixtureFetcher(WEB),
                     budget=Budget(max_fetches=20, results_per_query=12, **b), shortlist_extractor=factory, shortlist_k=2)


def test_failed_ir_on_the_shortlist_moves_to_next_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(model_budget, "LEDGER", tmp_path / "ledger.jsonl")
    res, tr = _run("Gluten-free vegetarian dinner for two, no oven", lambda record_dir: FakeIR())
    S = res.semantic
    assert S["findings"] and all(f["ir_status"] == "extraction_errors" for f in S["findings"])
    assert not S["extracted"] and not res.shortlist          # no validated candidate: nothing is shown as eligible
    assert any(e.stage == "recovery" for e in tr.events)      # the next preliminary-eligible candidates were assessed
    assert len([c for c in S["calls"] if c.get("candidate")]) > 2
    assert len([c for c in S["calls"] if c.get("candidate")]) <= Budget().max_ir
    assert res.request["text"] == parse_request("Gluten-free vegetarian dinner for two, no oven").text   # request kept


def test_recovery_respects_the_ir_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(model_budget, "LEDGER", tmp_path / "ledger.jsonl")
    res, _ = _run("Gluten-free vegetarian dinner for two, no oven", lambda record_dir: FakeIR(), max_ir=3)
    assert len([c for c in res.semantic["calls"] if c.get("candidate")]) <= 3


def test_valid_ir_stops_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(model_budget, "LEDGER", tmp_path / "ledger.jsonl")
    res, tr = run_agent(parse_request("scrambled eggs"), V1, HOME, FixtureSearch(WEB), FixtureFetcher(WEB),
                        budget=Budget(max_results=1), shortlist_extractor=lambda record_dir: FakeIR(fail_titles=set()),
                        shortlist_k=3)
    assert res.semantic["extracted"] and res.shortlist
    assert all(c in res.semantic["extracted"] for c in res.shortlist)
