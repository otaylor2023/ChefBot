"""find_recipe offline: a fake search LLM and fake pages (no network, no API key)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from recipe_ir.adapters import from_html  # noqa: E402
from recipe_ir.find import find_recipe, name_match, norm_tokens  # noqa: E402


def page(name, ingredients, steps):
    ld = {"@context": "https://schema.org", "@type": "Recipe", "name": name, "recipeIngredient": ingredients,
          "recipeInstructions": [{"@type": "HowToStep", "text": s} for s in steps], "cookTime": "PT10M"}
    return f'<html><script type="application/ld+json">{json.dumps(ld)}</script><body>ads</body></html>'


PAGES = {
    "https://it.example/uova-in-purgatorio": page("Uova in purgatorio", ["4 uova", "400 g di pomodori"],
                                                  ["Scaldate il sugo in padella.", "Aggiungete le uova e cuocete 5 minuti."]),
    "https://en.example/eggs-in-purgatory": page("Eggs in Purgatory", ["4 eggs", "1 can tomatoes"],
                                                 ["Simmer the sauce.", "Crack in the eggs; cook until set."]),
    "https://blog.example/no-data": "<html><body>Uova in purgatorio: my grandmother's story ...</body></html>",
    "https://thin.example/uova": page("Uova in purgatorio", ["uova"], ["Cuocete."]),
}


def fake_fetch(url):
    if url not in PAGES:
        raise OSError("HTTP Error 404: Not Found")
    doc = from_html(PAGES[url])
    doc.structured_hints["url"] = url
    return doc


class FakeClient:
    def __init__(self, reply, citations=()):
        msg = SimpleNamespace(content=reply, annotations=[{"type": "url_citation", "url_citation": {"url": u}} for u in citations])
        usage = SimpleNamespace(model_dump=lambda: {"cost": 0.01, "prompt_tokens": 100, "completion_tokens": 50})
        self.calls = []
        create = lambda **kw: (self.calls.append(kw), SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage))[1]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_name_match_ignores_accents_case_and_connectives():
    assert norm_tokens("Uova in Purgatorio") == ["uova", "purgatorio"]
    assert name_match("uova in purgatorio", "UOVA IN PURGATORIO: la ricetta") == 1.0
    assert name_match("pollo alla cacciatora", "Pollo à la cacciatora") == 1.0
    assert name_match("uova in purgatorio", "Eggs in Purgatory") == 0.0


def test_keeps_only_pages_with_recipe_data_and_ranks_by_name():
    reply = "```json\n" + json.dumps({"dish": "uova in purgatorio", "candidates": [
        {"url": "https://en.example/eggs-in-purgatory", "site": "en"},
        {"url": "https://blog.example/no-data", "site": "blog"},
        {"url": "https://gone.example/404", "site": "gone"},
        {"url": "https://thin.example/uova", "site": "thin"},
    ]}) + "\n```"
    client = FakeClient(reply, citations=["https://it.example/uova-in-purgatorio", "https://en.example/eggs-in-purgatory#x"])
    res = find_recipe("uova in purgatorio", client=client, fetch=fake_fetch, delay=0)

    # the search is told to use the web plugin, and its record keeps the whole exchange
    assert client.calls[0]["extra_body"]["plugins"][0]["id"] == "web"
    assert res.search["reply"] == reply and res.search["parsed"]["dish"] == "uova in purgatorio"
    # a cited page the list left out is still tried (after the list); a #fragment duplicate is not
    assert [c.url for c in res.candidates] == ["https://en.example/eggs-in-purgatory", "https://blog.example/no-data",
                                               "https://gone.example/404", "https://thin.example/uova",
                                               "https://it.example/uova-in-purgatorio"]
    why = {c.url.split("/")[2]: c.reason for c in res.candidates}
    assert why["blog.example"].startswith("no schema.org Recipe data")
    assert why["gone.example"].startswith("fetch failed")
    assert why["thin.example"].startswith("recipe data too thin")
    # the Italian page matches the name exactly and ranks first, though the search listed it last
    assert [c.url for c in res.kept] == ["https://it.example/uova-in-purgatorio", "https://en.example/eggs-in-purgatory"]
    best = res.best
    assert best.title == "Uova in purgatorio" and best.n_ingredients == 2 and best.n_steps == 2
    assert "Aggiungete le uova" in best.doc.text and best.hints["cookTime"] == "PT10M"


def test_unparsable_reply_falls_back_to_citations():
    res = find_recipe("uova in purgatorio", client=FakeClient("Here are some pages!", ["https://it.example/uova-in-purgatorio"]),
                      fetch=fake_fetch, delay=0)
    assert "parse_error" in res.search
    assert [c.url for c in res.kept] == ["https://it.example/uova-in-purgatorio"]


def test_translate_keeps_the_layout_and_flags_a_lost_step():
    from recipe_ir.find import translate
    it = fake_fetch("https://it.example/uova-in-purgatorio")
    en = ("Eggs in purgatory\n\nIngredients\n- 4 eggs\n- 400 g of tomatoes\n\nInstructions\n"
          "1. Heat the sauce in a pan.\n2. Add the eggs and cook for 5 minutes.\n")
    doc, rec = translate(it, client=FakeClient("```\n" + en + "```"))
    assert doc.text == en and rec["same_shape"]
    assert rec["original"] == {"title": "Uova in purgatorio", "ingredients": 2, "steps": 2}
    assert doc.structured_hints["url"] == "https://it.example/uova-in-purgatorio" and "translated_by" in doc.structured_hints
    assert rec["messages"][1]["content"] == it.text   # the trace keeps what was sent
    merged = en.replace("1. Heat the sauce in a pan.\n2. Add", "1. Heat the sauce in a pan, add")
    _, rec = translate(it, client=FakeClient(merged))
    assert not rec["same_shape"] and rec["english"]["steps"] == 1
