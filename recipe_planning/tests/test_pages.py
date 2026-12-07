"""Page kinds (recipe / roundup / video / other) and bounded, deduplicated roundup link selection. Synthetic pages."""
import json

from recipe_agent.pages import classify, is_video, roundup_links


def ld(obj):
    return f'<script type="application/ld+json">{json.dumps(obj)}</script>'


RECIPE = {"@type": "Recipe", "name": "Lentil soup", "recipeIngredient": ["1 cup lentils", "1 onion"]}


def test_single_recipe():
    assert classify("https://a.example/lentil-soup/", "<html>" + ld(RECIPE) + "</html>")[0] == "recipe"


def test_video_hosts():
    assert is_video("https://www.youtube.com/watch?v=x") and is_video("https://youtu.be/x") and is_video("https://m.tiktok.com/@a/1")
    assert not is_video("https://notyoutube.com.example/x")
    k, info = classify("https://www.youtube.com/watch?v=x", "")
    assert k == "video" and "not supported" in info["reason"]


def test_itemlist_roundup_follows_listed_urls_deduped_and_bounded():
    items = [{"@type": "ListItem", "position": i, "url": f"https://b.example/soup-{i}/"} for i in range(6)]
    items.append({"@type": "ListItem", "url": "https://b.example/soup-1/#frag"})
    page = "<html><h1>21 Vegan Soups</h1>" + ld({"@type": "ItemList", "itemListElement": items}) + "</html>"
    assert classify("https://b.example/vegan-soups/", page)[0] == "roundup"
    links = roundup_links("https://b.example/vegan-soups/", page, ["soup"], 4)
    assert len(links) == 4 and len({l["url"] for l in links}) == 4


def test_listicle_without_jsonld_prefers_recipe_links_over_other_roundups():
    body = "".join(f'<h2>{n}</h2><a href="/{s}/">Get the Recipe</a>' for n, s in
                   [("White bean soup", "white-bean-soup"), ("Spinach soup", "spinach-soup"), ("Lentil soup", "lentil-soup"),
                    ("Tomato soup", "tomato-soup")])
    body += '<a href="/easy-soup-recipes/">11 Easy Soup Recipes</a><a href="/category/soups-and-stews/">Soups</a>'
    body += '<a href="https://www.youtube.com/watch?v=1">Watch the video</a><a href="https://pinterest.com/pin/1-2">Pin it</a>'
    page = f"<html><head><title>25 Healthy Vegetarian Soup Recipes</title></head><body><h1>25 Healthy Vegetarian Soup Recipes</h1>{body}</body></html>"
    k, _ = classify("https://c.example/vegetarian-soup-recipes/", page)
    assert k == "roundup"
    urls = [l["url"] for l in roundup_links("https://c.example/vegetarian-soup-recipes/", page, ["vegetarian", "soup"], 4)]
    assert urls == [f"https://c.example/{s}/" for s in ("white-bean-soup", "spinach-soup", "lentil-soup", "tomato-soup")]


def test_nav_links_ignored_and_plain_article_is_other():
    page = '<html><title>About our kitchen</title><nav><a href="/best-soup-recipe/">Best soup</a></nav><p>hello</p></html>'
    assert classify("https://d.example/about-us/", page)[0] == "other"
    assert roundup_links("https://d.example/about-us/", page, ["soup"], 4) == []


def test_zero_yield_does_not_crash():
    from recipe_agent.checks import _scale
    from recipe_agent.request import parse_request
    from recipe_agent.extract import build_candidate
    page = '<html>' + ld({**RECIPE, "recipeYield": "0", "recipeInstructions": ["Cook lentils."]}) + '</html>'
    cand = build_candidate("https://a.example/x/", page)
    cand.servings = 0
    scale, note = _scale(parse_request("lentil soup for 2"), cand)
    assert scale is None and "invalid" in note


def test_list_style_titles_beyond_recipes():
    from recipe_agent.pages import ROUNDUP_TITLE
    for t in ["50 Easy One-Skillet Meals We're Making on Busy Nights", "The Best Quick and Easy Stove Top Meals",
              "20 Lazy Dinners For When You Simply Cannot Be Bothered"]:
        assert ROUNDUP_TITLE.search(t), t
    assert not ROUNDUP_TITLE.search("Garlic Butter Chicken")
    assert not ROUNDUP_TITLE.search("Chicken Soup in 30 Minutes")
