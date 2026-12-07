"""What kind of page a search result is, before we try to read it as a recipe.

  recipe   one Recipe in schema.org JSON-LD with ingredients (the normal recipe page)
  roundup  a list of other recipes ("27 vegetarian soups"): JSON-LD ItemList of URLs, several Recipe nodes, or a
           listicle title with many recipe-looking links; its links are followed (bounded), it is never a candidate
  video    a video host (YouTube, TikTok, ...): skipped before fetching, with the reason recorded
  other    anything else; read with the text fallback as before

Fetched pages are untrusted data: links are only collected, filtered and fetched through the same LiveFetcher limits.
"""
from __future__ import annotations
import json
import re
import urllib.parse
from html.parser import HTMLParser

from .web import normalize_url

VIDEO_HOSTS = ("youtube.com", "youtu.be", "tiktok.com", "vimeo.com", "instagram.com", "facebook.com", "dailymotion.com")
SKIP_HOSTS = VIDEO_HOSTS + ("pinterest.", "amazon.", "amzn.", "twitter.com", "x.com", "reddit.com", "walmart.com",
                            "target.com", "apple.com", "google.", "bit.ly", "linkedin.com", "threads.net", "yummly.com")
BAD_PATH = re.compile(r"/(tag|tags|category|categories|author|about|contact|privacy|terms|shop|store|cart|search|page/\d|"
                      r"wp-content|wp-json|feed|newsletter|subscribe|login|account|collections?|course|cookbooks?|"
                      r"meal-plans?|gift|ingredient-guide|glossary|faq|disclosure|policy|members?|video)s?(/|$)", re.I)
ROUNDUP_TITLE = re.compile(r"(\b\d{1,3}\+?\s[^|]{0,60}\b(recipes|meals|dinners|dishes|lunches|breakfasts|desserts|soups|salads)\b|"
                           r"\bbest\b[^|]{0,60}\b(recipes|meals|dinners|dishes)\b|\brecipes?\s+(round-?up|"
                           r"collection|ideas)\b|\bideas\b|\bour (favorite|best)\b)", re.I)
STOP = {"recipe", "recipes", "the", "and", "with", "for", "best", "easy", "how", "make", "to", "of", "a", "an", "in", "my"}


def host_of(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").lower().removeprefix("www.")


NOT_RECIPE_HOSTS = ("reddit.com", "pinterest.", "quora.com", "facebook.com", "instagram.com", "x.com", "twitter.com",
                    "amazon.", "walmart.com", "target.com", "tiktok.com")


def skip_reason(url: str) -> str | None:
    """Pages that are never a single readable recipe: skipped before fetching (saves the fetch budget)."""
    if is_video(url):
        return f"video-only page on {host_of(url)} (no readable ingredient list; not supported)"
    h = host_of(url)
    if any(x in h for x in NOT_RECIPE_HOSTS):
        return f"forum / social / shop page on {h} (not a recipe page)"
    return None


def is_video(url: str) -> bool:
    h = host_of(url)
    return any(h == v or h.endswith("." + v) for v in VIDEO_HOSTS)


def _jsonld_nodes(page: str) -> list:
    out = []
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S | re.I):
        try:
            out.append(json.loads(block))
        except (json.JSONDecodeError, ValueError):
            continue
    return out


def _walk(node):
    if isinstance(node, list):
        for n in node:
            yield from _walk(n)
    elif isinstance(node, dict):
        yield node
        for k in ("@graph", "mainEntity", "itemListElement", "item"):
            if k in node:
                yield from _walk(node[k])


def _types(n: dict) -> set[str]:
    t = n.get("@type")
    return set(t if isinstance(t, list) else [t]) if t else set()


def _title(page: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    h = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S | re.I)
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()
    return clean(h.group(1)) if h else clean(m.group(1)) if m else ""


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[tuple[str, str, bool]] = []     # href, anchor text, inside a heading
        self._a: dict | None = None
        self._h = 0
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("nav", "header", "footer", "aside"):
            self._skip += 1
        elif tag in ("h2", "h3", "h4"):
            self._h += 1
        elif tag == "a" and not self._skip:
            self._a = {"href": dict(attrs).get("href") or "", "text": "", "h": self._h > 0}

    def handle_endtag(self, tag):
        if tag in ("nav", "header", "footer", "aside"):
            self._skip = max(0, self._skip - 1)
        elif tag in ("h2", "h3", "h4"):
            self._h = max(0, self._h - 1)
        elif tag == "a" and self._a is not None:
            self.links.append((self._a["href"], re.sub(r"\s+", " ", self._a["text"]).strip(), self._a["h"]))
            self._a = None

    def handle_data(self, data):
        if self._a is not None:
            self._a["text"] += data


def classify(url: str, page: str) -> tuple[str, dict]:
    """-> (kind, info). info has 'reason' and, for roundups, 'title'."""
    if is_video(url):
        return "video", {"reason": f"video-only page on {host_of(url)} (no readable ingredient list; not supported)"}
    nodes = [n for root in _jsonld_nodes(page) for n in _walk(root)]
    recipes = [n for n in nodes if "Recipe" in _types(n) and n.get("recipeIngredient")]
    items = [n for n in nodes if "ItemList" in _types(n)]
    list_urls = _itemlist_urls(items, url)
    title = _title(page)
    if len(recipes) == 1 and len(list_urls) < 3:
        return "recipe", {"reason": "one schema.org Recipe with ingredients", "title": title}
    if len(list_urls) >= 3:
        return "roundup", {"reason": f"JSON-LD ItemList of {len(list_urls)} recipe links", "title": title}
    if len(recipes) >= 3:
        return "roundup", {"reason": f"{len(recipes)} Recipe blocks on one page", "title": title}
    if not recipes and ROUNDUP_TITLE.search(title or ""):
        n = len(_candidate_links(url, page, []))
        if n >= 4:
            return "roundup", {"reason": f"list-style title and {n} recipe-looking links", "title": title}
    return "other", {"reason": "no single Recipe block and not a recognizable roundup", "title": title}


def _itemlist_urls(items: list[dict], base: str) -> list[str]:
    out = []
    for it in items:
        for el in it.get("itemListElement") or []:
            if isinstance(el, dict):
                item = el.get("item")
                u = el.get("url") or (item.get("url") or item.get("@id") if isinstance(item, dict) else item)
                if isinstance(u, str) and u.startswith("http") and normalize_url(u) != normalize_url(base):
                    out.append(u)
    seen, uniq = set(), []
    for u in out:
        k = normalize_url(u)
        if k not in seen and "#" not in u:
            seen.add(k)
            uniq.append(u)
    return uniq


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def _candidate_links(base: str, page: str, terms: list[str]) -> list[tuple[float, str, str]]:
    p = _Links()
    try:
        p.feed(page)
    except Exception:
        return []
    want = _words(" ".join(terms))
    base_key = normalize_url(base)
    best: dict[str, tuple[float, str, str]] = {}
    for href, text, in_h in p.links:
        u = urllib.parse.urljoin(base, href)
        sp = urllib.parse.urlsplit(u)
        if sp.scheme not in ("http", "https") or not sp.hostname:
            continue
        h = host_of(u)
        if any(s in h for s in SKIP_HOSTS) or BAD_PATH.search(sp.path) or re.search(r"\.(jpe?g|png|gif|webp|pdf|mp4)$", sp.path, re.I):
            continue
        k = normalize_url(u.split("#")[0])
        if k == base_key or sp.path.count("-") < 1 or len(sp.path.strip("/")) < 6:
            continue
        if len(text) > 100 or re.fullmatch(r"(jump|print|pin|save|share|skip|rate|comment|read more|click).*", text, re.I):
            continue
        cta = bool(re.fullmatch(r"(get|see|view|grab|find) (the |this )?(full )?recipe.*", text, re.I))
        slug = _words(sp.path.replace("-", " ").replace("/", " "))
        listish = bool(re.search(r"recipes/?$|/\d+-[^/]*recipes", sp.path, re.I) or ROUNDUP_TITLE.search(text or ""))
        score = (3.0 * cta + 2.0 * in_h + 1.0 * len(want & (slug | _words(text)))
                 + (0.5 if "recipe" in (sp.path + text).lower() else 0) - 4.0 * listish)
        if score <= 0 and not text:
            continue
        if k not in best or score > best[k][0]:
            best[k] = (score, u.split("#")[0], text)
    return sorted(best.values(), key=lambda x: -x[0])


def roundup_links(url: str, page: str, terms: list[str], limit: int) -> list[dict]:
    """The most promising individual-recipe links on a roundup page: ItemList URLs first (in list order), then
    heading links / links whose slug or anchor text share words with the query. Deduplicated, at most `limit`."""
    nodes = [n for root in _jsonld_nodes(page) for n in _walk(root)]
    out, seen = [], set()
    for u in _itemlist_urls([n for n in nodes if "ItemList" in _types(n)], url):
        if not is_video(u) and not any(s in host_of(u) for s in SKIP_HOSTS):
            out.append({"url": u, "text": "", "why": "listed in the page's ItemList"})
    want = _words(" ".join(terms))
    if out and want:  # keep list order but put query-matching slugs first
        out.sort(key=lambda d: -len(want & _words(urllib.parse.urlsplit(d["url"]).path.replace("-", " "))))
    for score, u, text in _candidate_links(url, page, terms):
        out.append({"url": u, "text": text, "why": f"link on the page (score {score:g})"})
    res = []
    for d in out:
        k = normalize_url(d["url"])
        if k in seen:
            continue
        seen.add(k)
        res.append(d)
        if len(res) >= limit:
            break
    return res
