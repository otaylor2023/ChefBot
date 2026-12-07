"""Search and fetch providers. Everything the agent reads from the web goes through these interfaces, so tests
and the benchmark run offline (fixtures / replay) and live providers can be swapped.

SearchProvider.search(query: Query, k) -> [SearchResult]
PageFetcher.fetch(url) -> FetchResult (status, body, content_type, error)

Live fetching is bounded: http(s) only, no private/loopback/link-local destinations (checked for every redirect
hop), at most MAX_REDIRECTS redirects, MAX_BYTES per page, a timeout, HTML/text content types only. Fetched
content is untrusted data.
"""
from __future__ import annotations
import hashlib
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import yaml

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
TIMEOUT_S = 12
UA = "Mozilla/5.0 (compatible; recipe-agent research prototype)"
STOP = {"recipe", "recipes", "a", "an", "the", "for", "with", "and", "of", "to", "in", "easy", "best"}


@dataclass
class Query:
    id: str
    terms: list[str]
    exclude: list[str] = field(default_factory=list)
    rationale: str = ""

    def text(self) -> str:
        return " ".join(self.terms) + "".join(f' -"{x}"' if " " in x else f" -{x}" for x in self.exclude)


@dataclass
class SearchResult:
    url: str
    title: str
    snippet: str
    rank: int


@dataclass
class FetchResult:
    url: str
    status: int | None
    body: str = ""
    content_type: str = "text/html"
    error: str | None = None
    final_url: str | None = None


def normalize_url(url: str) -> str:
    """Dedupe key: lowercase host, no fragment, no tracking parameters, no trailing slash."""
    p = urllib.parse.urlsplit(url.strip())
    q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query) if not re.match(r"(utm_|fbclid|gclid|ref$|mc_)", k)]
    path = p.path.rstrip("/") or "/"
    return urllib.parse.urlunsplit((p.scheme.lower(), p.netloc.lower(), path, urllib.parse.urlencode(q), ""))


def _tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower().replace("-", " ")) if t not in STOP]


# ------------------------------------------------------------------ fixtures (offline, deterministic)
class FixtureWeb:
    """A frozen mini-web: fixtures/web/pages.yaml (pages) + search_index.yaml (what a search engine returns).
    Pages with `jsonld` are rendered to HTML with a JSON-LD Recipe block (the common real-site format); `html` and
    `text` pages are served as written; `status` other than 200 simulates blocked/missing pages."""

    def __init__(self, root: Path):
        self.root = root
        self.pages = {normalize_url(p["url"]): p for p in yaml.safe_load((root / "pages.yaml").read_text())["pages"]}
        self.index = yaml.safe_load((root / "search_index.yaml").read_text())["results"]

    @staticmethod
    def render(p: dict) -> tuple[str, str]:
        if "text" in p:
            return p["text"], "text/plain"
        if "html" in p:
            return p["html"], "text/html"
        ld = {"@context": "https://schema.org", "@type": "Recipe", **p["jsonld"]}
        body = (f"<html><head><title>{p['jsonld'].get('name', '')}</title>"
                f"<script type=\"application/ld+json\">{json.dumps(ld)}</script></head>"
                f"<body><h1>{p['jsonld'].get('name', '')}</h1><p>{p.get('blurb', '')}</p></body></html>")
        return body, "text/html"


class FixtureSearch:
    name = "fixture"

    def __init__(self, web: FixtureWeb):
        self.web = web

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        qt = set(_tokens(" ".join(q.terms)))
        scored = []
        for n, r in enumerate(self.web.index):
            hay = " ".join([r["title"], r.get("snippet", ""), " ".join(r.get("keywords", []))]).lower()
            ht = set(_tokens(hay))
            if any(x.lower() in hay for x in q.exclude):
                continue
            s = len(qt & ht)
            if s and s >= max(1, len(qt) // 2):
                scored.append((-s, n, r))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [SearchResult(r["url"], r["title"], r.get("snippet", ""), i + 1) for i, (_, _, r) in enumerate(scored[:k])]


class FixtureFetcher:
    name = "fixture"

    def __init__(self, web: FixtureWeb):
        self.web = web

    def fetch(self, url: str) -> FetchResult:
        p = self.web.pages.get(normalize_url(url))
        if p is None:
            return FetchResult(url, 404, error="not found (fixture)")
        st = p.get("status", 200)
        if st != 200:
            return FetchResult(url, st, error=p.get("error", f"HTTP {st}"))
        body, ct = FixtureWeb.render(p)
        if len(body.encode()) > MAX_BYTES:
            return FetchResult(url, st, error=f"page larger than {MAX_BYTES} bytes")
        return FetchResult(url, 200, body, ct, final_url=url)


# ------------------------------------------------------------------ record / replay
class Recorder:
    """Wraps live providers; saves every search response and page so the run can be replayed exactly."""

    def __init__(self, search, fetcher, cache_dir: Path):
        self.s, self.f, self.dir = search, fetcher, cache_dir
        (cache_dir / "pages").mkdir(parents=True, exist_ok=True)
        self.searches: dict[str, list[dict]] = {}
        self.name = f"record({getattr(search, 'name', '?')})"

    @property
    def last_error(self):
        return getattr(self.s, "last_error", None)

    @property
    def last_meta(self):
        return getattr(self.s, "last_meta", None)

    def search(self, q: Query, k: int = 8):
        res = self.s.search(q, k)
        self.searches[q.text()] = [asdict(r) for r in res]
        (self.dir / "searches.json").write_text(json.dumps(self.searches, indent=1))
        return res

    def fetch(self, url: str):
        r = self.f.fetch(url)
        key = hashlib.sha256(normalize_url(url).encode()).hexdigest()[:16]
        from datetime import datetime, timezone
        (self.dir / "pages" / f"{key}.json").write_text(json.dumps(
            {**asdict(r), "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
        return r


class ReplaySearch:
    name = "replay"

    def __init__(self, cache_dir: Path):
        self.searches = json.loads((cache_dir / "searches.json").read_text()) if (cache_dir / "searches.json").exists() else {}

    def search(self, q: Query, k: int = 8):
        return [SearchResult(**r) for r in self.searches.get(q.text(), [])][:k]


class ReplayFetcher:
    name = "replay"

    def __init__(self, cache_dir: Path):
        self.dir = cache_dir / "pages"

    def fetch(self, url: str):
        p = self.dir / f"{hashlib.sha256(normalize_url(url).encode()).hexdigest()[:16]}.json"
        if not p.exists():
            return FetchResult(url, None, error="not in replay cache")
        d = json.loads(p.read_text())
        return FetchResult(**{k: v for k, v in d.items() if k in FetchResult.__dataclass_fields__})


# ------------------------------------------------------------------ live
def _public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class LiveFetcher:
    name = "live"

    def __init__(self, timeout: float = TIMEOUT_S, max_bytes: int = MAX_BYTES, max_redirects: int = MAX_REDIRECTS):
        self.timeout, self.max_bytes, self.max_redirects = timeout, max_bytes, max_redirects
        self.opener = urllib.request.build_opener(_NoRedirect)

    def fetch(self, url: str) -> FetchResult:
        cur = url
        for _ in range(self.max_redirects + 1):
            p = urllib.parse.urlsplit(cur)
            if p.scheme not in ("http", "https") or not p.hostname:
                return FetchResult(url, None, error=f"refused: scheme/host not allowed ({cur[:80]})")
            if not _public_host(p.hostname):
                return FetchResult(url, None, error=f"refused: {p.hostname} is not a public address")
            req = urllib.request.Request(cur, headers={"User-Agent": UA, "Accept": "text/html,text/plain"})
            try:
                with self.opener.open(req, timeout=self.timeout) as r:
                    ct = r.headers.get("Content-Type", "")
                    if not re.search(r"text/html|text/plain|application/xhtml", ct):
                        return FetchResult(url, r.status, error=f"refused content type {ct!r}")
                    data = r.read(self.max_bytes + 1)
                    if len(data) > self.max_bytes:
                        return FetchResult(url, r.status, error=f"page larger than {self.max_bytes} bytes")
                    body = data.decode(r.headers.get_content_charset() or "utf-8", errors="replace")
                    return FetchResult(url, r.status, body, ct, final_url=cur)
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                    cur = urllib.parse.urljoin(cur, e.headers["Location"])
                    continue
                return FetchResult(url, e.code, error=f"HTTP {e.code}")
            except Exception as e:                     # timeouts, TLS, resets: a result, not a crash
                return FetchResult(url, None, error=f"{type(e).__name__}: {str(e)[:200]}")
        return FetchResult(url, None, error=f"more than {self.max_redirects} redirects")


class _DDGParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results, self._in, self._cur = [], None, {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if tag == "a" and "result__a" in cls:
            self._cur = {"url": a.get("href", ""), "title": "", "snippet": ""}
            self._in = "title"
        elif tag in ("a", "div") and "result__snippet" in cls:
            self._in = "snippet"

    def handle_endtag(self, tag):
        if self._in == "title" and tag == "a":
            self.results.append(self._cur)
            self._in = None
        elif self._in == "snippet" and tag in ("a", "div"):
            self._in = None

    def handle_data(self, data):
        if self._in == "title":
            self._cur["title"] += data
        elif self._in == "snippet" and self.results:
            self.results[-1]["snippet"] += data


class DuckDuckGoSearch:
    """Keyless best-effort web search through DuckDuckGo's HTML endpoint. May be rate limited or change format;
    failures are returned as an empty result list and traced by the caller."""
    name = "duckduckgo"

    def __init__(self, timeout: float = TIMEOUT_S):
        self.timeout = timeout
        self.last_error: str | None = None

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q.text() + " recipe"})
        self.last_error = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                status = r.status
                page = r.read(MAX_BYTES).decode("utf-8", errors="replace")
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return []
        if status != 200 or "result__a" not in page:
            self.last_error = (f"HTTP {status}, no result links parsed (DuckDuckGo likely served a bot challenge); "
                               "set BRAVE_API_KEY or use --urls")
            return []
        p = _DDGParser()
        p.feed(page)
        out = []
        for r in p.results:
            href = r["url"]
            if "uddg=" in href:
                href = urllib.parse.unquote(urllib.parse.parse_qs(urllib.parse.urlsplit(href).query).get("uddg", [href])[0])
            if href.startswith("http") and "duckduckgo.com" not in href:
                out.append(SearchResult(href, r["title"].strip(), r["snippet"].strip(), len(out) + 1))
        return out[:k]


class BraveSearch:
    """Brave Search API (BRAVE_API_KEY). The key stays in the backend environment."""
    name = "brave"

    def __init__(self, timeout: float = TIMEOUT_S):
        self.key = os.environ.get("BRAVE_API_KEY")
        if not self.key:
            raise RuntimeError("BRAVE_API_KEY is not set")
        self.timeout = timeout
        self.last_error = None
        self.last_meta: dict = {}

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": q.text() + " recipe", "count": k})
        req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": self.key})
        self.last_error, self.last_meta = None, {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read(MAX_BYTES))
                self.last_meta = {"status": r.status, **{h.lower(): r.headers.get(h) for h in
                                  ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset") if r.headers.get(h)}}
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return []
        return [SearchResult(x["url"], x.get("title", ""), re.sub(r"<[^>]+>", "", x.get("description", "")), i + 1)
                for i, x in enumerate(data.get("web", {}).get("results", [])[:k])]


class SerpApiSearch:
    """SerpApi (serpapi.com) Google results, key from SERP_API_KEY. The key is sent only to serpapi.com and is
    scrubbed from every error string; recorded searches store results, never the request URL."""
    name = "serpapi (Google)"
    ENDPOINT = "https://serpapi.com/search.json"

    def __init__(self, timeout: float = 25):
        self.key = os.environ.get("SERP_API_KEY")
        if not self.key:
            raise RuntimeError("SERP_API_KEY is not set")
        self.timeout = timeout
        self.last_error = None
        self.last_meta: dict = {}

    def _scrub(self, s: str) -> str:
        return s.replace(self.key, "***") if self.key else s

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        self.last_error, self.last_meta = None, {}
        url = self.ENDPOINT + "?" + urllib.parse.urlencode(
            {"engine": "google", "q": q.text() + " recipe", "num": max(k, 10), "hl": "en", "gl": "us", "api_key": self.key})
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}),
                                        timeout=self.timeout) as r:
                data = json.loads(r.read(MAX_BYTES))
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read(20000)).get("error", "")
            except Exception:
                msg = ""
            self.last_error = self._scrub(f"SerpApi HTTP {e.code}: {msg}"[:300])
            return []
        except Exception as e:
            self.last_error = self._scrub(f"SerpApi {type(e).__name__}: {e}"[:300])
            return []
        if data.get("error"):
            self.last_error = self._scrub(f"SerpApi: {data['error']}"[:300])
            return []
        meta = data.get("search_metadata") or {}
        self.last_meta = {"serpapi_id": meta.get("id"), "status": meta.get("status")}
        out = []
        for x in data.get("organic_results", []):
            link = x.get("link", "")
            if link.startswith("http"):
                out.append(SearchResult(link, x.get("title", ""), x.get("snippet", ""), len(out) + 1))
        if not out:
            self.last_error = "SerpApi returned no organic results"
        return out[:k]


def serpapi_account() -> dict:
    """Quota from SerpApi's account endpoint (free; does not use a search). Returns counts only, never the key."""
    key = os.environ.get("SERP_API_KEY")
    if not key:
        return {"error": "SERP_API_KEY is not set"}
    try:
        with urllib.request.urlopen("https://serpapi.com/account.json?" + urllib.parse.urlencode({"api_key": key}),
                                    timeout=15) as r:
            d = json.loads(r.read(200000))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}".replace(key, "***")[:200]}
    return {k: d.get(k) for k in ("plan_name", "searches_per_month", "plan_searches_left", "total_searches_left",
                                  "this_month_usage", "account_rate_limit_per_hour")}


PROVIDERS = ("brave", "serpapi", "duckduckgo")
PROVIDER_KEY = {"brave": "BRAVE_API_KEY", "serpapi": "SERP_API_KEY", "duckduckgo": None}
DEFAULT_PROVIDER = "brave"       # Jack's selection (2026-12-05): direct Brave Search API


def live_search_provider() -> str:
    """The live web-search provider, chosen EXPLICITLY: RECIPE_SEARCH_PROVIDER (brave | serpapi | duckduckgo),
    default brave. Which keys happen to exist never changes the choice (SERP_API_KEY being present does not select
    SerpApi), and there is no runtime fallback: a missing key for the selected provider is an error."""
    p = (os.environ.get("RECIPE_SEARCH_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if p not in PROVIDERS:
        raise RuntimeError(f"RECIPE_SEARCH_PROVIDER={p!r} is not one of {PROVIDERS}")
    return p


def make_live_search():
    p = live_search_provider()
    if PROVIDER_KEY[p] and not os.environ.get(PROVIDER_KEY[p]):
        raise RuntimeError(f"search provider {p} is selected but {PROVIDER_KEY[p]} is not set (no fallback)")
    return {"serpapi": SerpApiSearch, "brave": BraveSearch, "duckduckgo": DuckDuckGoSearch}[p]()


class UrlListSearch:
    """Live mode without a search API: the user's own candidate URLs (one per line), filtered by query words in
    the URL slug when any match, else all of them. Fetching still goes through LiveFetcher's limits."""
    name = "supplied-URL mode (no web search)"

    def __init__(self, urls: list[str]):
        self.urls = [u.strip() for u in urls if u.strip() and not u.strip().startswith("#")]
        self.last_error = None

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        qt = set(_tokens(" ".join(q.terms)))
        scored = sorted(((-len(qt & set(_tokens(u))), n, u) for n, u in enumerate(self.urls)))
        hits = [u for s, _, u in scored if s < 0] or [u for _, _, u in scored]
        hits = [u for u in hits if not any(x.lower().replace(" ", "-") in u.lower() for x in q.exclude)]
        return [SearchResult(u, u.rsplit("/", 2)[-2] if u.endswith("/") else u.rsplit("/", 1)[-1], "", i + 1)
                for i, u in enumerate(hits[:k])]


def make_providers(mode: str, fixtures: Path, cache_dir: Path | None = None, replay_dir: Path | None = None,
                   urls: list[str] | None = None):
    """mode: fixture | live | replay. Live records into cache_dir so the run can be replayed."""
    if mode == "fixture":
        web = FixtureWeb(fixtures)
        return FixtureSearch(web), FixtureFetcher(web)
    if mode == "replay":
        assert replay_dir is not None, "replay needs the cache directory of a recorded run"
        return ReplaySearch(replay_dir), ReplayFetcher(replay_dir)
    if mode == "live":
        search = UrlListSearch(urls) if urls else make_live_search()
        fetcher = LiveFetcher()
        if cache_dir:
            rec = Recorder(search, fetcher, cache_dir)
            return rec, rec
        return search, fetcher
    raise ValueError(mode)
