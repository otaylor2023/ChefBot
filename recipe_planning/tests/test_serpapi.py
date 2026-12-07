"""SerpApi provider: parsing, key never leaks into errors/records, provider chosen only by keys (no fallback)."""
import io
import json
import urllib.error

import pytest

from recipe_agent import web
from recipe_agent.web import Query, Recorder, SerpApiSearch

FAKE = "f" * 64


class _Resp(io.BytesIO):
    status = 200
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_parses_organic_results(monkeypatch):
    monkeypatch.setenv("SERP_API_KEY", FAKE)
    seen = {}
    def fake(req, timeout):
        seen["url"] = req.full_url
        return _Resp(json.dumps({"search_metadata": {"id": "abc", "status": "Success"}, "organic_results": [
            {"link": "https://example.org/a", "title": "A", "snippet": "s"}, {"link": "ftp://x"},
            {"link": "https://example.org/b", "title": "B"}]}).encode())
    monkeypatch.setattr(web.urllib.request, "urlopen", fake)
    s = SerpApiSearch()
    out = s.search(Query("q1", ["vegan", "curry"], ["fish sauce"]), 8)
    assert [r.url for r in out] == ["https://example.org/a", "https://example.org/b"] and [r.rank for r in out] == [1, 2]
    assert "engine=google" in seen["url"] and s.last_error is None and s.last_meta["serpapi_id"] == "abc"


def test_errors_scrub_key(monkeypatch, tmp_path):
    monkeypatch.setenv("SERP_API_KEY", FAKE)
    def fake(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "x", {}, io.BytesIO(json.dumps({"error": f"bad key {FAKE}"}).encode()))
    monkeypatch.setattr(web.urllib.request, "urlopen", fake)
    rec = Recorder(SerpApiSearch(), web.LiveFetcher(), tmp_path)
    assert rec.search(Query("q1", ["soup"]), 8) == []
    assert "401" in rec.last_error and FAKE not in rec.last_error
    assert FAKE not in (tmp_path / "searches.json").read_text()


def test_provider_is_explicit_not_key_driven(monkeypatch):
    monkeypatch.delenv("RECIPE_SEARCH_PROVIDER", raising=False)
    monkeypatch.setenv("SERP_API_KEY", FAKE)
    monkeypatch.setenv("BRAVE_API_KEY", "b" * 30)
    assert web.live_search_provider() == "brave"            # SERP_API_KEY present does not override the default
    s, f = web.make_providers("live", None)
    assert isinstance(s, web.BraveSearch) and isinstance(f, web.LiveFetcher)   # live never returns the catalog
    monkeypatch.setenv("RECIPE_SEARCH_PROVIDER", "serpapi")  # SerpApi only when explicitly selected
    assert isinstance(web.make_live_search(), SerpApiSearch)
    monkeypatch.setenv("RECIPE_SEARCH_PROVIDER", "brave")
    monkeypatch.delenv("BRAVE_API_KEY")
    with pytest.raises(RuntimeError):                        # selected key missing: error, no fallback to SerpApi
        web.make_live_search()
    monkeypatch.setenv("RECIPE_SEARCH_PROVIDER", "bing")
    with pytest.raises(RuntimeError):
        web.live_search_provider()


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        SerpApiSearch()
