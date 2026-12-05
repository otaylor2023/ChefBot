"""A dish's name -> recipe pages on the web (the step before adapters.from_url).

An LLM with web search (OpenRouter's web plugin) proposes candidate URLs; each one is then fetched with
adapters.from_url and kept only if the page carries schema.org Recipe JSON-LD, so the recipe text always comes from
the page, never from the LLM. Candidates are ranked by how well the page's own recipe name matches the dish asked for
(accents and case ignored), then by the search's order.

Every call is recorded (the request, the raw reply, the cited URLs, its cost) so a run can be read back.
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .adapters import from_url
from .schema import SourceDocument

DEFAULT_SEARCH_MODEL = os.getenv("RECIPE_SEARCH_MODEL", "anthropic/claude-sonnet-5.5")

SYSTEM = """You find recipe pages on the web for a dish the user names. Use web search.

Return pages that each hold ONE recipe for that dish, written out (ingredients and steps): no roundups ("20 best ...")
no videos, no forum threads, no shops. Prefer sites from the dish's home country searched in its own language (an
Italian dish: Italian sites such as GialloZafferano, Cucchiaio d'Argento, Sale&Pepe, Misya), then well-known recipe
sites in English. Recipe sites that publish schema.org Recipe data are best. Only URLs you saw in search results:
never build or guess a URL.

Reply with ONE JSON object and nothing else:
{"dish": "<the dish's usual name>", "language": "<its original language>",
 "candidates": [{"url": "...", "site": "...", "title": "<the page's recipe title>", "why": "<a few words>"}]}"""

STOP = {"a", "al", "alla", "alle", "allo", "ai", "agli", "all", "and", "con", "da", "de", "del", "della", "delle",
        "di", "e", "ed", "il", "in", "la", "le", "lo", "of", "the", "with", "un", "una", "uno"}


def norm_tokens(text: str) -> list[str]:
    """Lower case, accents stripped, words of 2+ letters minus connectives: 'Uova in Purgatorio' -> [uova, purgatorio]."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z]+", t) if len(w) > 1 and w not in STOP]


def name_match(dish: str, title: str) -> float:
    """Share of the dish's words found in the page's recipe title (0..1)."""
    want, have = norm_tokens(dish), set(norm_tokens(title))
    return sum(w in have for w in want) / len(want) if want else 0.0


@dataclass
class Candidate:
    url: str
    rank: int                      # position in the search's list (0 = first)
    site: str = ""
    why: str = ""
    kept: bool = False
    reason: str = ""               # why it was kept or dropped
    title: str = ""                # the recipe's name on the page (JSON-LD)
    n_ingredients: int = 0
    n_steps: int = 0
    match: float = 0.0             # name_match(dish, title)
    hints: dict[str, Any] = field(default_factory=dict)
    fetch_s: float = 0.0
    doc: SourceDocument | None = field(default=None, repr=False)

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("doc")
        return d


@dataclass
class FindResult:
    dish: str
    candidates: list[Candidate]
    search: dict[str, Any]         # the search call: request, raw reply, citations, usage

    @property
    def kept(self) -> list[Candidate]:
        return sorted((c for c in self.candidates if c.kept), key=lambda c: (-c.match, c.rank))

    @property
    def best(self) -> Candidate | None:
        return self.kept[0] if self.kept else None

    def to_json(self) -> dict:
        return {"dish": self.dish, "search": self.search, "candidates": [c.to_json() for c in self.candidates],
                "ranked": [c.url for c in self.kept]}


def _json_object(text: str) -> dict:
    """The first JSON object in a reply (tolerates ```json fences and prose around it)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return json.loads(m.group(0))


def openrouter_client():
    from openai import OpenAI
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=300)


def search(dish: str, k: int = 8, model: str = DEFAULT_SEARCH_MODEL, client=None) -> tuple[list[dict], dict]:
    """Ask the search LLM for candidate pages. Returns (candidates as dicts, the call's record)."""
    client = client or openrouter_client()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Dish: {dish}\nFind up to {k} recipe pages for it."}]
    extra = {"plugins": [{"id": "web", "max_results": k}], "usage": {"include": True}}
    t = time.perf_counter()
    resp = client.chat.completions.create(model=model, messages=messages, max_tokens=3000, extra_body=extra)
    latency = round(time.perf_counter() - t, 2)
    msg = resp.choices[0].message
    content = msg.content or ""
    cited = [a["url_citation"]["url"] for a in (getattr(msg, "annotations", None) or [])
             if isinstance(a, dict) and a.get("type") == "url_citation"]
    cited += [a.url_citation.url for a in (getattr(msg, "annotations", None) or [])
              if not isinstance(a, dict) and getattr(a, "type", "") == "url_citation"]
    usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None and hasattr(resp.usage, "model_dump") else {}
    record = {"model": model, "messages": messages, "plugins": extra["plugins"], "reply": content,
              "citations": cited, "usage": usage, "latency_s": latency}
    try:
        parsed = _json_object(content)
        record["parsed"] = parsed
        found = [c for c in parsed.get("candidates", []) if isinstance(c, dict) and c.get("url")]
    except (ValueError, json.JSONDecodeError) as e:
        record["parse_error"] = str(e)
        found = []
    # Cited pages the reply's list left out still count (after the list, in citation order).
    listed = {c["url"] for c in found}
    found += [{"url": u, "site": "", "why": "cited by the search"} for u in cited if u not in listed]
    seen, unique = set(), []
    for c in found:
        u = c["url"].split("#", 1)[0]
        if u.startswith(("http://", "https://")) and u not in seen:
            seen.add(u)
            unique.append({**c, "url": u})
    return unique, record


def _count(doc: SourceDocument) -> tuple[str, int, int]:
    lines = doc.text.splitlines()
    title = lines[0].strip() if lines else ""
    part = "head"
    n_ing = n_steps = 0
    for line in lines[1:]:
        s = line.strip()
        if s == "Ingredients":
            part = "ing"
        elif s == "Instructions":
            part = "steps"
        elif part == "ing" and s.startswith("- "):
            n_ing += 1
        elif part == "steps" and re.match(r"\d+\. ", s):
            n_steps += 1
    return title, n_ing, n_steps


def check(dish: str, cand: dict, rank: int, fetch: Callable[[str], SourceDocument] = from_url) -> Candidate:
    """Fetch one candidate; keep it only if the page has Recipe JSON-LD with ingredients and 2+ steps."""
    c = Candidate(url=cand["url"], rank=rank, site=cand.get("site", ""), why=cand.get("why", ""))
    t = time.perf_counter()
    try:
        doc = fetch(c.url)
    except Exception as e:  # network, HTTP 403/404, bad encoding: dropped, with the reason
        c.reason = f"fetch failed: {type(e).__name__}: {str(e)[:160]}"
        c.fetch_s = round(time.perf_counter() - t, 2)
        return c
    c.fetch_s = round(time.perf_counter() - t, 2)
    c.hints = dict(doc.structured_hints)
    if doc.structured_hints.get("source") != "json-ld":
        c.reason = "no schema.org Recipe data on the page (its text would carry ads and comments)"
        return c
    c.title, c.n_ingredients, c.n_steps = _count(doc)
    c.match = round(name_match(dish, c.title), 2)
    if c.n_steps < 2 or c.n_ingredients < 1:
        c.reason = f"recipe data too thin ({c.n_ingredients} ingredients, {c.n_steps} steps)"
        return c
    c.kept, c.reason, c.doc = True, "recipe data found", doc
    return c


TRANSLATE_SYSTEM = """You translate a recipe into English for a cooking robot's recipe parser. Be faithful:

- Keep the exact layout: the title line, a blank line, "Ingredients", one "- " line per ingredient, a blank line,
  "Instructions", one numbered line per step ("1. ", "2. ", ...). Same number of ingredients and steps, same order.
- Translate every sentence whole. Add nothing (no tips, no times, no heat levels the original does not state), drop
  nothing, merge nothing, split nothing.
- Keep quantities, units and times exactly as stated, in words a parser reads: "qualche minuto" -> "a few minutes",
  "circa 5 minuti" -> "about 5 minutes", "q.b." -> "to taste".
- Use plain kitchen words: "padella" -> "pan", "passata di pomodoro" -> "tomato passata", "uova" -> "eggs".
- Fix obvious typos only when the meaning is certain.
- If the recipe is already in English, return it unchanged.

Reply with the translated recipe only: no preamble, no notes, no code fences."""


def translate(doc: SourceDocument, model: str = DEFAULT_SEARCH_MODEL, client=None) -> tuple[SourceDocument, dict]:
    """The recipe in English, same layout (title, Ingredients, numbered Instructions). Returns (the English document,
    the call's record). The record says whether the ingredient and step counts survived: a translation that merges
    or drops a step would change what gets extracted."""
    from .adapters import from_text
    client = client or openrouter_client()
    messages = [{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": doc.text}]
    t = time.perf_counter()
    resp = client.chat.completions.create(model=model, messages=messages, max_tokens=4000, temperature=0,
                                          extra_body={"usage": {"include": True}})
    latency = round(time.perf_counter() - t, 2)
    text = (resp.choices[0].message.content or "").strip()
    text = re.sub(r"^```[a-z]*\n|\n```$", "", text).strip() + "\n"
    out = from_text(text)
    out.structured_hints = {**doc.structured_hints, "translated_by": model}
    before, after = _count(doc), _count(out)
    usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None and hasattr(resp.usage, "model_dump") else {}
    record = {"model": model, "messages": messages, "reply": text, "usage": usage, "latency_s": latency,
              "original": {"title": before[0], "ingredients": before[1], "steps": before[2]},
              "english": {"title": after[0], "ingredients": after[1], "steps": after[2]},
              "same_shape": before[1:] == after[1:]}
    return out, record


def find_recipe(dish: str, k: int = 8, model: str = DEFAULT_SEARCH_MODEL, client=None,
                fetch: Callable[[str], SourceDocument] = from_url, delay: float = 1.0,
                enough: int | None = None) -> FindResult:
    """Search, then fetch candidates in the search's order (politely, `delay` s apart) until `enough` are kept
    (default: all of them)."""
    found, record = search(dish, k, model, client)
    out: list[Candidate] = []
    for i, cand in enumerate(found):
        if i and delay:
            time.sleep(delay)
        out.append(check(dish, cand, i, fetch))
        if enough and sum(c.kept for c in out) >= enough:
            break
    return FindResult(dish, out, record)
