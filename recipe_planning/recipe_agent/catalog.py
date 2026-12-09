"""Local recipe catalog: many real recipes without a search API.

Recipe sites publish sitemaps listing every post. `catalog build` reads the sitemaps of a few recipe sites, takes
a seeded sample of post URLs, fetches each page politely (robots.txt respected, one request per second overall,
sites interleaved), and keeps only pages that carry schema.org Recipe JSON-LD. For each it stores the JSON-LD node
(title, image, times, yield, ingredients, instructions) plus url, site, retrieval time and a page hash.

catalog/ is git-ignored (third-party content, kept locally like real_source captures). A run in catalog mode is
offline: CatalogSearch ranks entries for a query, CatalogFetcher serves the stored JSON-LD as a page, so the
normal extraction and checks run unchanged and the fetch budget costs nothing.

python -m recipe_agent catalog build [--per-site 150] [--seed 1]
python -m recipe_agent catalog stats
"""
from __future__ import annotations
import fcntl
import gzip
import hashlib
import json
import math
import random
import re
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from .extract import image_url
from .web import UA, FetchResult, LiveFetcher, Query, SearchResult, _tokens

ROOT = Path(__file__).resolve().parent.parent
CAT = ROOT / "catalog"
ENTRIES = CAT / "entries.jsonl"
SITES = {
    # host: (sitemap index, regex a child sitemap must match, regex a recipe URL must match)
    "www.justonecookbook.com": ("https://www.justonecookbook.com/sitemap_index.xml", r"post-sitemap", r"\.com/[a-z0-9-]+/$"),
    "www.themediterraneandish.com": ("https://www.themediterraneandish.com/sitemap_index.xml", r"post-sitemap", r"\.com/[a-z0-9-]+/$"),
    "www.loveandlemons.com": ("https://www.loveandlemons.com/sitemap.xml", r"post", r"\.com/[a-z0-9-]+/$"),
    "minimalistbaker.com": ("https://minimalistbaker.com/sitemap_index.xml", r"post-sitemap", r"\.com/[a-z0-9-]+/$"),
    "www.budgetbytes.com": ("https://www.budgetbytes.com/sitemap_index.xml", r"post-sitemap", r"\.com/[a-z0-9-]+/$"),
    "www.kingarthurbaking.com": ("https://www.kingarthurbaking.com/sitemap.xml", r"sitemap", r"/recipes/[a-z0-9-]+-recipe$"),
}
NOT_RECIPE = re.compile(r"/(?:about|contact|privacy|shop|category|tag|page|author|guide|how-to|best-|gift|review)", re.I)


WRITE_LOCK = CAT / ".write.lock"


@contextmanager
def writer_lock():
    """THE lock for every writer of the recipe corpus (catalog/entries.jsonl, catalog/tried.json, catalog/quarantine.jsonl,
    and the chat's saved web discoveries). A file lock, so it holds across processes (server, worker, merge)."""
    CAT.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _get(url: str, timeout: float = 20) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host not in SITES:
        raise ValueError(f"not a catalog site: {host}")
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/xml,text/xml,text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(20_000_000)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace")


def _locs(xml: str) -> list[str]:
    return [u.strip() for u in re.findall(r"<loc>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</loc>", xml, re.S)]


def _is_sitemap(u: str) -> bool:
    return bool(re.search(r"\.xml(?:\.gz)?(?:\?|$)", u))


def sitemap_urls(host: str) -> list[str]:
    index, child_rx, url_rx = SITES[host]
    cache = CAT / "sitemaps" / f"{host}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    locs = _locs(_get(index))
    children = [u for u in locs if _is_sitemap(u) and re.search(child_rx, u)]
    urls = [u for u in locs if not _is_sitemap(u)]
    for c in children[:40]:
        time.sleep(1.0)
        try:
            urls += [u for u in _locs(_get(c)) if not _is_sitemap(u)]
        except Exception as e:                       # one broken child sitemap does not stop the build
            print(f"   sitemap {c}: {type(e).__name__}")
    urls = sorted({u for u in urls if re.search(url_rx, u) and not NOT_RECIPE.search(u)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(urls))
    return urls


def _recipe_node(body: str) -> dict | None:
    from recipe_ir.adapters import _find_recipe
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', body, re.S | re.I):
        try:
            r = _find_recipe(json.loads(block))
        except json.JSONDecodeError:
            continue
        if r and r.get("recipeIngredient") and r.get("recipeInstructions"):
            return r
    return None


def _text(v) -> str:
    if isinstance(v, list):
        return ", ".join(_text(x) for x in v)
    if isinstance(v, dict):
        return _text(v.get("name", ""))
    return re.sub(r"<[^>]+>", " ", str(v or "")).strip()


SUPPLIED = ROOT / "catalog_supplied"   # recipes the team supplied (tracked in git; never fetched from the web)


def load_entries(supplied: bool = True) -> list[dict]:
    """The catalog's entries, plus (supplied=True) the team's supplied recipes. The catalog's builders pass False."""
    out = [json.loads(line) for line in ENTRIES.read_text().splitlines() if line.strip()] if ENTRIES.exists() else []
    seen = {e["url"] for e in out}
    for f in sorted(SUPPLIED.glob("*.json")) if supplied and SUPPLIED.is_dir() else []:
        e = json.loads(f.read_text())
        if e["url"] not in seen:
            out.append(e)
    return out


def build(per_site: int = 150, seed: int = 1, delay: float = 1.0) -> None:
    CAT.mkdir(parents=True, exist_ok=True)
    done = {e["url"] for e in load_entries(supplied=False)}
    tried_p = CAT / "tried.json"
    tried = set(json.loads(tried_p.read_text())) if tried_p.exists() else set()
    queues = {}
    for host in SITES:
        rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
        try:
            # read robots.txt with OUR user agent (robotparser's own urllib UA gets 403 from some sites, which it
            # turns into "disallow everything"); the rules in the file are then applied as written
            rp.parse(_get(f"https://{host}/robots.txt").splitlines())
            urls = [u for u in sitemap_urls(host) if rp.can_fetch(UA, u)]
        except Exception as e:
            print(f"{host}: skipped ({type(e).__name__}: {str(e)[:80]})")
            continue
        random.Random(seed).shuffle(urls)
        have = sum(1 for u in done if host in u)
        queues[host] = [u for u in urls if u not in tried][: max(0, int(per_site * 1.6) - have)]
        print(f"{host}: {len(urls)} post URLs allowed by robots.txt, {have} in catalog, {len(queues[host])} to try")
    fetcher = LiveFetcher()
    kept = Counter(e["site"] for e in load_entries(supplied=False))
    with writer_lock(), ENTRIES.open("a") as out:   # held for the whole (legacy, direct-append) build
        while any(queues.values()):
            for host in list(queues):
                if not queues[host] or kept[host] >= per_site:
                    queues[host] = []
                    continue
                url = queues[host].pop(0)
                tried.add(url)
                r = fetcher.fetch(url)
                node = _recipe_node(r.body) if r.body else None
                if node:
                    e = {"url": url, "site": host, "title": _text(node.get("name")) or url,
                         "image": image_url(node.get("image")), "description": _text(node.get("description"))[:300],
                         "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "sha256": hashlib.sha256(r.body.encode()).hexdigest(), "jsonld": node}
                    out.write(json.dumps(e) + "\n")
                    out.flush()
                    kept[host] += 1
                print(f"{'+' if node else '.'} {r.status or '-'} {url}" + (f"  {r.error}" if r.error else ""))
                time.sleep(delay)
            tried_p.write_text(json.dumps(sorted(tried)))
    print(f"catalog: {sum(kept.values())} recipes {dict(kept)}")


def stats() -> dict:
    es = load_entries()
    s = {"recipes": len(es), "by_site": dict(Counter(e["site"] for e in es)),
         "with_image": sum(1 for e in es if e.get("image"))}
    print(json.dumps(s, indent=1))
    return s


def page_for(entry: dict) -> str:
    """The stored JSON-LD as a minimal page: build_candidate reads it exactly as it reads the live page's JSON-LD."""
    return ('<html><head><script type="application/ld+json">' + json.dumps(entry["jsonld"]).replace("</", "<\\/")
            + "</script></head><body></body></html>")


class CatalogIndex:
    """BM25 over title (x3), category/cuisine/keywords (x2) and ingredient lines (x1)."""

    def __init__(self, entries: list[dict]):
        self.entries = entries
        self.docs = []
        for e in entries:
            n = e["jsonld"]
            fields = [(e["title"], 3), (" ".join(_text(n.get(k)) for k in ("recipeCategory", "recipeCuisine", "keywords")), 2),
                      (" ".join(_text(i) for i in n.get("recipeIngredient", [])), 1)]
            tf = Counter()
            for text, w in fields:
                for t in _tokens(text):
                    tf[_stem(t)] += w
            self.docs.append(tf)
        self.N = len(self.docs) or 1
        self.df = Counter(t for d in self.docs for t in d)
        self.avg = sum(sum(d.values()) for d in self.docs) / self.N

    def search(self, terms: list[str], exclude: list[str], k: int) -> list[int]:
        q = [_stem(t) for t in _tokens(" ".join(terms))]
        ex = [_stem(t) for x in exclude for t in _tokens(x)]
        scored = []
        for i, d in enumerate(self.docs):
            if any(t in d for t in ex):
                continue
            L = sum(d.values())
            s = 0.0
            for t in q:
                if t in d:
                    idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * L / self.avg))
            if s > 0:
                # coordination: a recipe matching every query word ranks above one matching a single frequent word
                # ("vegetarian soup" should not surface a vegetarian caramel sauce first)
                hit = sum(1 for t in set(q) if t in d) / max(1, len(set(q)))
                scored.append((-s * hit * hit, i))
        return [i for _, i in sorted(scored)[:k]]


def _stem(t: str) -> str:
    from recipe_ir.choose import _singular
    return _singular(t.replace("-", ""))


class CatalogSearch:
    name = "local recipe catalog (sitemap sample; no web search)"

    def __init__(self, entries: list[dict] | None = None):
        self.idx = CatalogIndex(entries if entries is not None else load_entries())
        self.last_error = None if self.idx.entries else "catalog is empty: run `python -m recipe_agent catalog build`"

    def search(self, q: Query, k: int = 8) -> list[SearchResult]:
        hits = self.idx.search(q.terms, q.exclude, k)
        return [SearchResult(self.idx.entries[i]["url"], self.idx.entries[i]["title"],
                             self.idx.entries[i].get("description", "")[:160], n + 1) for n, i in enumerate(hits)]


class CatalogFetcher:
    name = "local recipe catalog"

    def __init__(self, entries: list[dict] | None = None):
        self.by_url = {e["url"]: e for e in (entries if entries is not None else load_entries())}

    def fetch(self, url: str) -> FetchResult:
        e = self.by_url.get(url)
        if e is None:
            return FetchResult(url, None, error="not in the local catalog")
        return FetchResult(url, 200, page_for(e), "text/html", final_url=url)


def main(cmd: str, per_site: int = 150, seed: int = 1) -> None:
    build(per_site, seed) if cmd == "build" else stats()
