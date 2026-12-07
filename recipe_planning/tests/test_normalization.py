"""Normalization (parsing) defects, kept apart from dietary-policy decisions: these tests say nothing about which
foods are compatible with a diet, only that the same food is recognized whatever its written form."""
import pytest
from recipe_ir.choose import _singular, normalize_name
from recipe_agent.checks import KNOWN_FOODS, _term_re


@pytest.mark.parametrize("plural,singular", [
    ("blueberries", "blueberry"), ("strawberries", "strawberry"), ("cherries", "cherry"),
    ("leaves", "leaf"), ("halves", "half"), ("loaves", "loaf"), ("knives", "knife"),
    ("tomatoes", "tomato"), ("potatoes", "potato"), ("radishes", "radish"), ("peaches", "peach"),
    ("boxes", "box"), ("olives", "olive"), ("cloves", "clove"), ("chives", "chive"), ("onions", "onion"),
    ("cookies", "cookie"), ("brownies", "brownie"), ("pies", "pie"), ("cheeses", "cheese"), ("turkeys", "turkey"),
])
def test_plural_to_singular(plural, singular):
    assert _singular(plural) == singular


@pytest.mark.parametrize("word", ["hummus", "couscous", "asparagus", "molasses", "citrus", "glass", "swiss", "egg",
                                  "rice", "tofu", "oats"[:-1]])
def test_non_plurals_unchanged(word):
    assert _singular(word) == word


@pytest.mark.parametrize("raw,name", [
    ("1 cup fresh blueberries", "fresh blueberry"),
    ("1/4 cup parsley leaves, chopped", "parsley leaf"),
    ("2 large tomatoes, diced", "large tomato"),
    ("1 can (15 oz) chickpeas, drained", "chickpea"),
])
def test_ingredient_names_singular(raw, name):
    assert normalize_name(raw).endswith(name.split()[-1])


def test_known_food_terms_have_real_singulars():
    """Every known food is recognized in singular form, and no malformed stem (blueberrie, leave, tomatoe) is made."""
    bad = [t for t in KNOWN_FOODS if t.endswith(("ie", "oe")) and t + "s" in KNOWN_FOODS and not t.endswith(("pie", "cookie"))]
    assert not bad, bad
    for plural in [t for t in KNOWN_FOODS if t.endswith("ies")]:
        assert plural[:-3] + "y" in KNOWN_FOODS, plural


@pytest.mark.parametrize("term,text,hit", [
    ("blueberry", "2 cups blueberries", True), ("turkey", "ground turkeys", True), ("turkey", "turkey", True),
    ("leaf", "bay leaves", True), ("meat", "cooked meats", True), ("anchovy", "anchovies", True),
    ("nut", "nutmeg", False), ("ham", "hamburger buns", False),
])
def test_conflict_terms_match_plural_forms_only(term, text, hit):
    assert bool(_term_re(term).search(text)) is hit


@pytest.mark.parametrize("raw,name", [
    ("1 large yellow or white onion, sliced", "yellow onion"), ("pinch of sweet or smoked paprika", "sweet paprika"),
    ("2 tbsp butter or oil", "butter"), ("1 cup milk or water", "milk"),
])
def test_modifier_alternatives_keep_the_food_noun(raw, name):
    assert normalize_name(raw) == name


@pytest.mark.parametrize("line,header", [("For spice mixture", True), ("For the sauce:", True), ("Sauce:", True),
                                         ("1 cup for serving", False), ("Forest mushrooms, 2 cups", False)])
def test_sub_recipe_headers_are_not_ingredients(line, header):
    from recipe_agent.extract import HEADER_LINE
    assert bool(HEADER_LINE.match(line)) is header


@pytest.mark.parametrize("raw,name,verdict", [
    ("1 celery rib (chopped)", "celery rib", "pass"), ("3 cups broccoli florets", "broccoli floret", "pass"),
    ("2 garlic cloves", "garlic clove", "pass"), ("2 pork ribs", "pork rib", "fail"),
])
def test_part_words_name_a_piece_of_the_food(raw, name, verdict):
    """Normalization only: a part word does not hide a conflict (pork rib still fails)."""
    from recipe_agent.checks import diet_verdict
    assert diet_verdict("vegetarian", raw, None, name)[0] == verdict


def test_catalog_search_prefers_recipes_matching_every_word():
    from recipe_agent.catalog import CatalogSearch
    from recipe_agent.web import Query
    def e(url, title, kw, ings):
        return {"url": url, "title": title, "site": "x", "jsonld": {"keywords": kw, "recipeIngredient": ings}}
    cat = [e("a", "Bourbon Caramel Sauce", "vegetarian, vegetarian, dessert", ["sugar"]),
           e("b", "Tomato Soup", "vegetarian", ["tomato"]), e("c", "Chicken Soup", "", ["chicken"])]
    hits = CatalogSearch(cat).search(Query("q", ["vegetarian", "soup"]), 3)
    assert hits[0].url == "b"


@pytest.mark.parametrize("raw,name", [
    ("Olive or avocado oil", "olive oil"), ("1 Japanese or Chinese eggplant", "japanese eggplant"),
    ("1 medium red, orange, or yellow bell pepper, finely diced", "red bell pepper"),
    ("2 tbsp agave or maple syrup", "agave syrup"), ("salt or to taste", "salt"),
])
def test_more_alternative_forms(raw, name):
    assert normalize_name(raw) == name


def test_part_and_accent_forms():
    from recipe_agent.checks import _recognized, DIET
    r = DIET["rules"]["vegetarian"]
    assert _recognized("pecan half", r) == _recognized("pecan", r) is not None
    assert _recognized("garlic bulb", r) == "garlic"
    assert normalize_name("1 block firm or extra-firm tofu").endswith("firm tofu")


# ---- meal history and variety (context vs constraints)
def test_recent_meal_alone_is_context_not_constraint():
    from recipe_agent.request import parse_request
    r = parse_request("I had Indian earlier. Dinner for two?")
    assert [m.cuisine for m in r.recent_meals] == ["indian"] and r.variety is None
    assert not [c for c in r.constraints if c.kind == "cuisine"]           # never a hidden exclusion or preference
    assert not any("health" in a or "light" in a or "protein" in a for a in r.assumptions)   # no nutrition inferred


def test_something_different_steers_soft_and_search():
    from recipe_agent.agent import QueryPlanner
    from recipe_agent.request import parse_request
    r = parse_request("I had Indian earlier; something different tonight")
    assert r.variety.mode == "different" and r.variety.avoid == ["indian"] and r.variety.force == "soft"
    q1 = QueryPlanner().initial(r)[0]
    assert "indian" in q1.exclude and "indian" not in q1.terms


def test_explicit_anything_but_is_hard_and_tired_of_is_soft():
    from recipe_agent.request import parse_request
    assert parse_request("anything but Mexican, I'm vegetarian").variety.force == "hard"
    r = parse_request("tired of chicken, something with fish for 3")
    assert r.variety.force == "soft" and r.variety.avoid == ["chicken"]
    assert ("protein", "fish") in [(c.kind, c.value) for c in r.constraints]
    assert ("protein", "chicken") not in [(c.kind, c.value) for c in r.constraints]


def test_variety_followup_merges():
    from recipe_agent.request import parse_request, update_request
    r = update_request(parse_request("vegetarian dinner for two"), "oh wait, I had Thai for lunch, something different")
    assert r.variety.avoid == ["thai"] and [c.value for c in r.hard()] == ["vegetarian"] and r.servings == 2
