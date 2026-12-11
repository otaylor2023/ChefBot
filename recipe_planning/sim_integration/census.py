"""Which missing simulator skill blocks the most otherwise-compatible corpus recipes? A MODEL-FREE pre-screen of
all catalog recipes (JSON-LD ingredient lines + instruction text), not an IR-validated count: it estimates, per
recipe, the capabilities it would need beyond today's simulator, then counts recipes blocked by exactly that set.
Uses the same food-kind rule as the binding (recipe_ir/to_sim.kind_of_food) and the generated sim constraints.

    ~/.venvs/recipe_agent/bin/python sim_integration/census.py      -> sim_integration/census.json + printout
"""
import collections, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recipe_agent.catalog import load_entries               # noqa: E402
from recipe_agent.extract import parse_ingredient           # noqa: E402
from recipe_ir.to_sim import _alternatives, kind_of_food, load_constraints  # noqa: E402

C = load_constraints()
KINDS = [k for k in C["food_kinds"] if k != "cracked egg"]
SEASON = re.compile(r"\b(salt|pepper|peppercorns?|paprika|cumin|cinnamon|nutmeg|oregano|thyme|basil|rosemary|sage|"
                    r"parsley|cilantro|dill|chives|chili powder|chili flakes|red pepper flakes|garlic powder|onion powder|"
                    r"curry powder|turmeric|za'?atar|spice|seasoning|herbs?|cayenne|ginger powder|vanilla)\b", re.I)
FAT = re.compile(r"\b(oil|ghee|lard|cooking spray|shortening)\b", re.I)
CUT = re.compile(r"\b(chop\w*|dic(e|ed|ing)|slic\w*|minc\w*|grat\w*|shred\w*|julienn\w*|halv\w*|quarter\w*|cub(e|ed|es)|"
                 r"peel\w*|cut|cutting|trim\w*|zest\w*)\b", re.I)
OVEN = re.compile(r"\b(oven|bake[ds]?|baking|roast\w*|broil\w*|air.?fr\w*)\b", re.I)
OTHER_OPS = {"blend": r"\b(blend\w*|food processor|puree\w*|pulse)\b", "drain": r"\b(drain\w*|strain\w*|colander)\b",
             "cover": r"\b(cover\w*|lid)\b", "knead/shape": r"\b(knead\w*|roll out|shape\w*|form into)\b",
             "chill/freeze": r"\b(refrigerat\w*|chill\w*|freez\w*|ice bath|ice water)\b",
             "microwave": r"\bmicrowav\w*\b", "grill": r"\bgrill\w*\b", "deep-fry": r"\bdeep.?fr\w*\b"}


def needs(entry):
    j = entry.get("jsonld") or {}
    lines = [l for l in (j.get("recipeIngredient") or []) if isinstance(l, str)]
    instr = json.dumps(j.get("recipeInstructions", ""))
    out, unknown_foods = set(), []
    for n, raw in enumerate(lines, 1):
        ing = parse_ingredient(n, raw)
        if ing.optional:
            continue
        name = ing.name or raw
        if any(kind_of_food(a, KINDS) for a in _alternatives(name)):
            if ing.prep:
                out.add("cut")
            continue
        if SEASON.search(raw):
            out.add("season")
        elif FAT.search(raw):
            out.add("oil/fat")
        else:
            unknown_foods.append(name)
    if unknown_foods:
        out.add("new food kinds")
    if CUT.search(instr):
        out.add("cut")
    if OVEN.search(instr):
        out.add("oven/bake")
    for k, rx in OTHER_OPS.items():
        if re.search(rx, instr, re.I):
            out.add(k)
    return out, unknown_foods, len(lines)


def main():
    rows = []
    for e in load_entries():
        n, unk, nlines = needs(e)
        if nlines:
            rows.append({"url": e["url"], "title": e["title"], "needs": sorted(n), "unknown_foods": unk[:6]})
    total = len(rows)
    sets = collections.Counter(tuple(r["needs"]) for r in rows)
    pass_all = [r for r in rows if not r["needs"]]
    no_new_food = [r for r in rows if "new food kinds" not in r["needs"]]
    single = collections.Counter(r["needs"][0] for r in no_new_food if len(r["needs"]) == 1)
    # unlock counts: recipes that need nothing beyond the sim's foods + the named skills
    combos = [("cut",), ("season",), ("oil/fat",), ("cut", "season"), ("season", "oil/fat"), ("cut", "season", "oil/fat"),
              ("cut", "season", "oil/fat", "cover"), ("cut", "season", "oil/fat", "oven/bake")]
    unlock = {"+".join(c): sum(1 for r in rows if r["needs"] and set(r["needs"]) <= set(c)) for c in combos}
    any_need = collections.Counter(x for r in no_new_food for x in r["needs"])
    food_gaps = collections.Counter(f.lower() for r in rows for f in r["unknown_foods"])
    out = {"method": "model-free pre-screen of JSON-LD (not IR-validated); a recipe 'needs' a capability when its "
                     "ingredients or instructions mention it", "constraints_source": C["source"], "recipes": total,
           "pass_prescreen_today": len(pass_all), "pass_prescreen_today_titles": [r["title"] for r in pass_all],
           "need_only_sim_foods": len(no_new_food),
           "blocked_by_exactly_one_capability (sim foods only)": dict(single.most_common()),
           "unlocked_if_added (recipes needing nothing else)": unlock,
           "capability mentioned among sim-food-only recipes": dict(any_need.most_common()),
           "top missing food kinds": food_gaps.most_common(25),
           "top need sets": [[list(k), v] for k, v in sets.most_common(15)]}
    near = [r for r in rows if len(r["unknown_foods"]) <= 1]     # full rows regenerate from the catalog
    (HERE / "census.json").write_text(json.dumps({**out, "rows_with_at_most_one_missing_food": near}, indent=1))
    print(json.dumps(out, indent=1)[:3500])


if __name__ == "__main__":
    main()
