"""Meal request text -> MealRequest (typed constraints with force, scope and the words they came from).

Deterministic by default (no model call). An LLM parser can be plugged in through `RequestParser`; its output is
merged so that it can ADD constraints or clarifications but never drop or weaken a hard constraint the rules found.

Force: "must / need / required / allergic / celiac / can't eat / no X" -> hard; "prefer / would like / ideally /
if possible" -> soft. A diet word with no marker ("a gluten-free dinner") is taken as hard and the assumption is
stated. Cuisine, dish and protein with no marker are soft ("with chicken" is a preference unless it says must).
Every hard restriction from any guest applies to the shared meal.
"""
from __future__ import annotations
import hashlib
import re
from pathlib import Path
import yaml
from .contracts import RecentMeal, Variety, Clarification, Constraint, Guest, MealRequest, Unsupported

HERE = Path(__file__).resolve().parent
DIET = yaml.safe_load((HERE / "rules" / "diet_rules.yaml").read_text())
ALIASES: dict[str, str] = DIET["aliases"]
UNMODELED: list[str] = DIET["unmodeled"]

HARD = re.compile(r"\b(must|has to|have to|needs? to|needs?|required?|requirement|mandatory|can'?t eat|cannot eat|"
                  r"can'?t have|cannot have|allergic|allergy|allergies|celiac|coeliac|intolerant|intolerance|strictly|"
                  r"no|without|avoid|never|only)\b", re.I)
SOFT = re.compile(r"\b(prefer|preferably|would like|i'?d like|ideally|if possible|maybe|perhaps|would be nice|"
                  r"in the mood for|craving|love|something like|bonus|nice to have|rather)\b", re.I)
CUISINES = ["italian", "mexican", "thai", "indian", "chinese", "japanese", "korean", "mediterranean", "french",
            "greek", "american", "vietnamese", "middle eastern", "spanish"]
PROTEINS = ["chicken", "beef", "pork", "tofu", "fish", "salmon", "shrimp", "eggs", "egg", "beans", "lentils",
            "chickpeas", "turkey", "lamb", "tempeh"]
DISHES = ["stir fry", "stir-fry", "pasta", "soup", "salad", "curry", "tacos", "omelet", "omelette", "frittata",
          "rice bowl", "fried rice", "sandwich", "risotto", "stew", "noodles", "scrambled eggs", "skillet"]
MEALS = ["breakfast", "brunch", "lunch", "dinner", "supper", "snack", "dessert"]
FOOD_WORDS = ["cake", "cookies", "cookie", "bread", "brownies", "muffins", "pancakes", "waffles", "chili", "burger", "burgers",
              "pizza", "casserole", "lasagna", "enchiladas", "dumplings", "pie", "quiche", "wrap", "wraps", "burrito",
              "sushi", "ramen", "smoothie", "oatmeal", "granola", "dessert", "breakfast", "lunch", "snack", "bowl", "sandwich",
              "kebab", "skewers", "meatballs", "nuggets", "fries", "hash", "toast", "porridge", "chowder", "gumbo", "paella",
              "grilled cheese", "mac and cheese", "fritters", "falafel", "hummus", "shakshuka"]
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "a couple": 2, "couple": 2, "twelve": 12, "a dozen": 12, "dozen": 12, "twenty": 20, "fifty": 50,
           "a hundred": 100, "hundred": 100}
_NUMW = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|fifty|a hundred|hundred|a dozen|a couple)"
GUEST_WORDS = r"((?:my|our) (?:guest|friend|wife|husband|partner|son|daughter|kid|mom|dad|mother|father|roommate|sister|" \
              r"brother|boss|colleague)s?|(?:a|one|the|our) (?:guest|friend)s?|guests?|friends?|one of (?:them|us|the guests)|" \
              r"(?:the )?kids|everyone else|her|him|they)"
SELF_NONE = re.compile(r"\bI (?:have|'ve got) no (?:dietary )?restrictions\b|\bI(?:'m| am) fine with anything\b|"
                       r"\bI eat (?:anything|everything)\b", re.I)


# Uncheckable taste / texture / style wishes: captured as SOFT Unsupported (stated as unchecked), used as search words
# when `search` is set; never filtered on. Order matters: negated forms first.
DESCRIPTORS = [
    (r"\bnot (?:too |very |that )?spicy\b|\bmild\b|\bno spice\b", "not spicy", None),
    (r"(?<!not )(?<!not too )\bspicy\b|\bwith (?:some )?heat\b", "spicy", "spicy"),
    (r"\bcrunch(?:y)?\b", "crunchy", "crunchy"), (r"\bcrisp(?:y)?\b", "crispy", "crispy"),
    (r"\bchees(?:y|e-?filled)\b", "cheesy", "cheesy"), (r"\bcreamy\b", "creamy", "creamy"),
    (r"\bcomfort(?:ing)? food\b|\bcomforting\b|\bcozy\b", "comfort food", "comfort food"),
    (r"\bhealth(?:y|ier)\b|\bnutritious\b", "healthy", "healthy"),
    (r"\blight(?:er)?\b(?! (?:brown|soy|olive))", "light", "light"), (r"\bfresh\b(?! (?:stuff|ingredients|produce))", "fresh", None),
    (r"\bfilling\b|\bhearty\b", "filling", "hearty"),
    (r"(?<!nothing too )(?<!nothing )(?<!not too )(?<!not )\b(?:fancy|impressive|impress|elegant|special occasion|date night)\b",
     "impressive / special", None),
    (r"\bnothing (?:too )?fancy\b|\bnot (?:too )?fancy\b|\bsimple\b|\bbeginner\b|\bnot (?:too )?complicated\b",
     "simple", "easy"),
    (r"\b(?:cheap|budget|inexpensive|affordable|frugal)\b", "cheap", "cheap"),
    (r"\bone[- ]pot\b|\bone[- ]pan\b|\bsheet[- ]pan\b", "one-pot", "one pot"),
    (r"\bmake[- ]ahead\b|\bmeal[- ]prep\b", "make-ahead", "make ahead"),
    (r"\bminimal (?:clean ?up|dishes)\b|\bfew dishes\b|\beasy clean ?up\b", "minimal cleanup", None),
    (r"\bair[- ]fr(?:y|yer)\b", "air fryer", "air fryer"), (r"\bslow[- ]cooker\b|\bcrock[- ]?pot\b", "slow cooker", "slow cooker"),
    (r"\binstant pot\b|\bpressure cooker\b", "pressure cooker", "instant pot"),
    (r"\bsweet and sour\b", "sweet and sour", "sweet and sour"),
    (r"\bsmok(?:y|ed|ey)\b", "smoky", "smoky"), (r"\bsavou?ry\b", "savory", None), (r"\bbbq\b|\bbarbecue\b", "bbq", "bbq"),
    (r"\bsomething nice\b|\bnice (?:dinner|meal|lunch)\b", "something nice", None),
    (r"\b(?:\d|two|three|four|multi)[- ]course\b", "multi-course meal", None),
    (r"\bcan'?t chop\b|\bno chopping\b|\b(?:minimal|easy|little|no) prep\b", "minimal chopping / prep", None),
    (r"(?<!no )(?<!without a )(?<!without )\bmicrowave\b(?! is broken)", "microwave only", "microwave"),
]

# equipment a request can ASK FOR (kept as a soft unchecked wish in the request; the helpers below expose it to the
# planner, the ranking and the kitchen-conflict note). Canonical names match rules/equipment.yaml where it lists them.
REQUESTABLE_EQUIPMENT = {"slow cooker": "slow cooker", "air fryer": "air fryer", "pressure cooker": "pressure cooker"}


def requested_equipment(req) -> list[str]:
    return [REQUESTABLE_EQUIPMENT[u.text] for u in req.unsupported if u.force == "soft" and u.text in REQUESTABLE_EQUIPMENT]


def intent_words(req) -> list[str]:
    """What the person asked to eat, in their words, beyond the typed slots: dish words (FOOD_WORDS) and the search
    words of soft style wishes. Earlier meals are context and never count. Used for search AND for relevance ranking,
    so a word that steers the search also counts when ordering the results."""
    text = req.text.lower()
    for rm in req.recent_meals or []:
        text = text.replace((rm.source_text or "").lower(), " ")
    words = {lab: srch for _, lab, srch in DESCRIPTORS if srch}
    out = [w for w in FOOD_WORDS if w not in MEALS and re.search(r"\b" + re.escape(w) + r"\b", text)]
    out += [words[u.text] for u in req.unsupported if u.force == "soft" and u.text in words
            and u.text not in REQUESTABLE_EQUIPMENT]
    return list(dict.fromkeys(out))
# "no X" where X is not a food: requirements no rule can check (hard Unsupported), or noise (dropped)
NONFOOD_EXCL = {"cooking": "no cooking (no heat)", "cook": "no cooking (no heat)", "heat": "no cooking (no heat)",
                "shopping": "only what I already have (no shopping)", "fresh": "pantry staples only (no fresh ingredients)"}
NOISE = re.compile(r"^(wait|way|worries|problem|problems|rush|idea|clue|thanks|thank you|stuff|fuss|mess|clean ?up|"
                   r"preference|more|longer|time|hurry|big deal|pressure|on|up|off|matter|everything|anything|all|"
                   r"a lot|lots|so much|most things|many things|nothing)\b")
FILLER_TAIL = re.compile(r"\s+\b(actually|please|thanks|though|at all|either|anymore|tonight|today|lol|haha|for now)\b.*$")
PRONOUNS = {"it", "them", "that", "those", "this", "these"}
USE_UP = re.compile(r"(?<!eating )(?<!eaten )(?<!had )(?<!ate )\b(?:(?:there'?s|there is|i have|we have|i'?ve got|we'?ve got)"
                    r"\s+(?=(?:a |an |some |half a |half an |a half )?(?:bag|can|bunch|pound|lb|head|box|jar|pack|package|tin|bowl|"
                    r"container)s?\s+of)|need to use up|use up|using up|need to use|lots of|a lot of|plenty of|tons of|leftover|left-over)"
                    r"\s+(?:(?:a|an|half a|half an|a half|some|the|my|our)\s+)?(?:(?:bag|can|bunch|pound|lb|head|box|jar|pack|package|"
                    r"tin|bowl|container)s?\s+of\s+)?(?:(?:fresh|frozen|ground|cooked|roast|roasted|grilled|canned|ripe|overripe|rotisserie|"
                    r"old|extra|spare|stale|day-old|homemade|store-bought|big|small|large|whole|baked|steamed)\s+)*"
                    r"(?P<what>[a-z]+)", re.I)
CUISINE_CUES = {
    "indian": ["masala", "tikka", "dal", "dhal", "daal", "paneer", "biryani", "korma", "vindaloo", "naan", "chana", "saag",
               "tandoori", "samosa", "aloo", "pakora", "palak", "makhani"],
    "mexican": ["taco", "tacos", "enchilada", "enchiladas", "burrito", "quesadilla", "fajita", "fajitas", "tostada",
                "tamale", "tamales", "pozole", "chilaquiles", "mole", "carnitas", "elote"],
    "italian": ["pasta", "risotto", "lasagna", "gnocchi", "carbonara", "marinara", "pesto", "parmigiana", "bolognese",
                "pizza", "spaghetti", "penne", "ravioli", "minestrone", "focaccia"],
    "thai": ["pad thai", "green curry", "red curry", "tom yum", "tom kha", "larb", "satay", "panang", "massaman"],
    "chinese": ["lo mein", "chow mein", "kung pao", "mapo", "dumpling", "dumplings", "fried rice", "wonton", "char siu"],
    "japanese": ["teriyaki", "ramen", "miso", "sushi", "udon", "katsu", "donburi", "yakitori", "tempura", "soba", "onigiri"],
    "korean": ["kimchi", "bulgogi", "bibimbap", "gochujang", "japchae", "tteokbokki"],
    "greek": ["souvlaki", "moussaka", "spanakopita", "tzatziki", "gyro", "gyros"],
    "vietnamese": ["pho", "banh mi", "bun cha"],
}
_FOOD_WORDS = CUISINES + DISHES + PROTEINS
_HIST_VERB = r"(?:(?:i|we)(?:'ve| have)?\s+(?:already\s+)?|(?:^|(?<=[.;,!?] ))(?:just )?)(?:had|ate|eaten|cooked|made|ordered|got takeout|grabbed|did)"
_HIST = re.compile(r"\b(?P<already>(?:i|we)(?:'ve| have)?\s+already\s+(?:had|ate|eaten|cooked|made))?" r"(?(already)|" + _HIST_VERB +
                   r")\s+(?P<what>(?:some |a |an |the |leftover )?[a-z][a-z' \-]{1,40}?)\s*(?P<when>earlier(?: today)?|today|"
                   r"yesterday|last night|for (?:lunch|breakfast|dinner|brunch)(?: today| yesterday)?|this (?:week|morning|"
                   r"afternoon)|(?:twice|three times|two nights|every day|all) (?:this|last)? ?week|the other day|(?:on )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
                   r"two days ago|last week)?(?=\s*(?:[,.;!?]|$|\s+(?:and|so|but|then|now)\b))", re.I)
_TIRED = re.compile(r"\b(?:tired of|sick of|bored of|bored with|had enough(?: of)?|so much|too much)\s+(?P<what>[a-z][a-z' \-]{1,30}?)"
                    r"(?:\s+(?:lately|recently|this week))?(?=\s*(?:[,.;!?]|$|\s+(?:and|so|but|then)\b))", re.I)
_DIFFERENT = re.compile(r"\b(?:something (?:different|else|new)|anything else|neither of (?:those|them)|none of (?:those|them)|a change of pace|switch(?:ing)? it up|mix(?:ing)? it up|"
                        r"different (?:from|than) (?:that|before|usual|last night)|change it up|not the same|(?:so |but )?not that(?: again)?|"
                        r"not those|something besides that)\b", re.I)
_NOT_AGAIN = re.compile(r"\b(?:not|no)\s+(?:more\s+)?(?P<what>[a-z][a-z \-]{1,25}?)\s+again\b", re.I)
_HARD_AVOID = re.compile(r"\b(?:anything but|anything except|something other than|(?:can'?t|cannot|shouldn'?t) be|"
                         r"(?:i|we) don'?t want(?: any)?|no|not)\s+(?P<what>" + "|".join(CUISINES) + r")(?:\s+food)?\b", re.I)
_SAME = re.compile(r"\b(?:same (?:thing|as) (?:as )?(?:last night|yesterday|before)|again tonight|one more time)\b", re.I)


def _food_of(what: str) -> dict:
    low = what.lower()
    out = {"cuisine": next((c for c in CUISINES if re.search(r"\b" + c + r"\b", low)), None),
           "dish": next((d for d in DISHES if re.search(r"\b" + re.escape(d) + r"s?\b", low)), None),
           "protein": next((p for p in PROTEINS if re.search(r"\b" + p + r"s?\b", low)), None)}
    if not out["dish"]:
        out["dish"] = next((cue for cues in CUISINE_CUES.values() for cue in cues if re.search(r"\b" + re.escape(cue) + r"\b", low)), None)
    if out["dish"] and not out["cuisine"]:
        out["cuisine"] = next((c for c, cues in CUISINE_CUES.items() if out["dish"] in cues), None)
    return out


def _history(text: str) -> tuple[list[RecentMeal], Variety | None, list[tuple[int, int]], list[str]]:
    """Recent meals and explicit variety wishes, plus the spans they cover (masked before constraint parsing, so
    'I had Indian earlier' never turns into a cuisine preference) and any assumptions made."""
    meals, spans, notes = [], [], []
    avoid, force, vsrc, mode, inferred = [], "soft", [], None, False
    found = list(_HIST.finditer(text))
    cont = re.compile(r"\s*(?:,|and|,\s*and)\s+(?P<what>[a-z][a-z' \-]{1,30}?)\s+(?P<when>(?:on )?(?:mon|tues|wednes|thurs|"
                      r"fri|satur|sun)day|yesterday|last night|today|earlier|this morning|for (?:lunch|breakfast|dinner))\b", re.I)
    for m in list(found):                  # "We had Italian Monday and Mexican Tuesday": the continuation is history too
        pos = m.end()
        while (c := cont.match(text, pos)) is not None:
            found.append(c)
            pos = c.end()
    for m in re.finditer(r"\b(?P<what>breakfast|lunch|brunch|dinner last night)\s+was\s+(?P<food>[a-z][a-z' \-]{1,30}?)(?=\s*(?:[,.;!?]|$|\s+(?:and|so|but)\b))", text, re.I):
        f = _food_of(m.group("food"))
        if any(f.values()):
            meals.append(RecentMeal(text=m.group("food").strip(), when=m.group("what").lower(), source_text=m.group(0).strip(), **f))
            spans.append(m.span())
    for m in found:
        what = m.group("what").strip()
        f = _food_of(what)
        if not any(f.values()) and not m.group("when"):
            continue                       # "I made sure ..." / "we cooked it": not a meal mention
        if re.search(r"\s(from|of|with|for|in)$", what, re.I) or re.search(r"\bhave (?:cooked|made)\b", m.group(0), re.I):
            continue                       # "I have cooked rice from yesterday": leftovers on hand, not a meal eaten
        meals.append(RecentMeal(text=re.sub(r"^(some|a|an|the)\s+", "", what, flags=re.I), when=m.group("when"),
                                source_text=m.group(0).strip(), **f))
        spans.append(m.span())
        if "already" in m.re.groupindex and m.group("already") and any(f.values()):
            mode, inferred = mode or "different", True
            avoid += [v for v in (f["cuisine"], f["dish"]) if v] or [f["protein"]]
            vsrc.append(m.group(0).strip())
            notes.append(f"'{m.group(0).strip()}' read as a mild wish for something different (soft: ranking and search only)")
    for m in _TIRED.finditer(text):
        f = _food_of(m.group("what"))
        if any(f.values()):
            mode = "different"
            avoid += [v for v in (f["cuisine"], f["dish"], f["protein"]) if v][:1]
            vsrc.append(m.group(0).strip())
            spans.append(m.span())
            if not any(rm.source_text == m.group(0).strip() for rm in meals):
                meals.append(RecentMeal(text=m.group("what").strip(), when="lately", source_text=m.group(0).strip(), **f))
    for m in _NOT_AGAIN.finditer(text):
        f = _food_of(m.group("what"))
        if any(f.values()):
            mode = "different"
            avoid += [v for v in (f["cuisine"], f["dish"], f["protein"]) if v][:1]
            vsrc.append(m.group(0).strip())
            spans.append(m.span())
    for m in _HARD_AVOID.finditer(text):
        mode, force = "different", "hard"
        avoid.append(m.group("what").lower())
        vsrc.append(m.group(0).strip())
        spans.append(m.span())
    for m in _DIFFERENT.finditer(text):
        mode = "different"
        vsrc.append(m.group(0).strip())
        inferred = False
        avoid += [v for rm in meals for v in (rm.cuisine, rm.dish) if v] or [rm.protein for rm in meals if rm.protein]
    if _SAME.search(text) and mode is None:
        mode = "same"
        vsrc.append(_SAME.search(text).group(0))
    var = None
    if mode:
        explicit = any(_DIFFERENT.search(x) or _TIRED.search(x) or _NOT_AGAIN.search(x) or _HARD_AVOID.search(x) for x in vsrc)
        var = Variety(mode=mode, avoid=list(dict.fromkeys(a for a in avoid if a)), force=force, source_text="; ".join(vsrc),
                      inferred=inferred and not explicit)
        if mode == "different" and not var.avoid:
            notes.append("'something different' with no earlier meal named: nothing specific to steer away from; "
                         "say what you had to use it")
    return meals, var, spans, notes


def _antecedent(prefix: str, b: "_Builder") -> str | None:
    """What 'it'/'them' refers to: the nearest earlier 'no X' / 'out of X' / 'with X' food, else the last exclusion."""
    excl = [c.value for c in b.constraints if c.kind == "exclude_ingredient"]
    for x in reversed(list(re.finditer(r"\b(?:out of|no|without|with|have|got|some)\s+(?:the |some |any )?"
                                       r"([a-z][a-z\-]+(?: [a-z\-]+)?)", prefix.lower()))):
        w = FILLER_TAIL.sub("", x.group(1)).strip().split(",")[0].strip()
        w = re.sub(r"\s+(?:so|and|but|please)$", "", w)
        if w and w not in PRONOUNS and not NOISE.match(w):
            return next((e for e in excl if e.rstrip("s") == w.rstrip("s") or e in w), w)
    return excl[-1] if excl else None


def _diet_exceptions(text: str, b: "_Builder") -> None:
    """'plant-based but honey is ok', 'vegetarian though fish is fine': a modeled diet with an exception the user
    allows. The plain diet would reject what they allowed, so it is NOT used as a proxy: the requirement becomes an
    explicit hard Unsupported (blocking question)."""
    for m in re.finditer(r"\b(?:but|though|although|except(?: that)?|,)\s+(?P<food>[a-z][a-z ]{1,25}?)\s+(?:is|are|would be|is totally)\s+"
                         r"(?:ok|okay|fine|allowed|alright|good)\b", text.lower()):
        food = m.group("food").strip()
        for c in [c for c in b.constraints if c.kind == "diet" and c.force == "hard" and c.value in DIET["rules"]]:
            inc = DIET["rules"][c.value].get("incompatible", [])
            unk = DIET["rules"][c.value].get("unknown_if", [])
            if any(re.search(r"\b" + re.escape(x) + r"s?\b", food) for x in inc + unk) or food.rstrip("s") in {
                    "fish", "honey", "egg", "seafood", "shellfish", "dairy", "cheese", "milk"} and c.value in ("vegan", "vegetarian"):
                b.constraints.remove(c)
                txt = f"{DIET['rules'][c.value]['label']}, but {food} allowed"
                b.unsupported.append(Unsupported(id=f"u{len(b.unsupported) + 1}", text=txt, force="hard", scope=list(c.scope),
                                                 source_text=c.source_text,
                                                 why=f"a diet with an exception is not modeled: plain {c.value} would reject the {food} you allowed"))
                b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[],
                                            question=f"'{txt}' is not a modeled diet. Which specific ingredients must be avoided?"))


def _descriptors(text: str, b: "_Builder") -> None:
    low, taken = text.lower(), []
    for rx, label, _search in DESCRIPTORS:
        for m in re.finditer(rx, low):
            if any(a < m.end() and m.start() < z for a, z in taken):
                continue
            taken.append(m.span())
            if label not in {u.text for u in b.unsupported}:
                b.unsupported.append(Unsupported(id=f"u{len(b.unsupported) + 1}", text=label, force="soft",
                                                 source_text=text[max(0, m.start() - 25):m.end() + 25].strip(),
                                                 why="taste / texture / style wish: no rule checks it (used only as a search word)"))
            break


def _use_up(text: str, b: "_Builder") -> None:
    for m in USE_UP.finditer(text):
        w = m.group("what").lower()
        if w in ("of", "the", "and", "time", "stuff", "things", "food", "recipes", "ideas", "people", "fun") or len(w) < 3:
            continue
        v = "egg" if w in ("eggs", "egg") else (w[:-1] if w.endswith("s") and not w.endswith("ss") else w)
        if not any(c.kind in ("protein", "require_ingredient") and c.value.rstrip("s") == v for c in b.constraints):
            b.add("protein" if v in PROTEINS else "require_ingredient", v, "soft", m.group(0),
                  note="you have it to use up (a preference, not a requirement)")


def _contradictions(text: str, b: "_Builder", variety, meals) -> None:
    low = text.lower()
    gf = next((c for c in b.constraints if c.kind == "diet" and c.value == "gluten_free" and c.force == "hard"), None)
    if gf and re.search(r"\b(?:regular|wheat|all[- ]purpose|whole[- ]wheat|bread) flour\b", low) and not re.search(
            r"\b(?:no|without|instead of|not)\s+(?:\w+\s+)?(?:regular|wheat|all[- ]purpose) flour", low):
        b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[gf.id],
                                    question="Regular wheat flour contains gluten, so the recipe cannot be gluten-free. "
                                             "Which matters more: gluten-free, or using regular flour?"))
    for c in [c for c in b.constraints if c.kind == "diet" and c.force == "hard" and c.value in DIET["rules"]]:
        for t in sorted(DIET["rules"][c.value].get("incompatible", []), key=len, reverse=True):
            if c.value == "gluten_free" and "flour" in t:
                continue               # handled above with its own wording
            m = re.search(r"\b(?:with|using|plus|add|adding|including|real|regular|actual|proper)\s+(?:some\s+|real\s+|a\s+)?"
                          r"(?:[a-z]+\s+)?" + re.escape(t) + r"s?\b", low)
            if m and not re.search(r"\b(?:vegan|plant[- ]based|dairy[- ]free|gluten[- ]free|meatless|fake|mock|faux)\s+(?:[a-z]+\s+)?" + re.escape(t), low):
                b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[c.id],
                                            question=f"'{m.group(0)}' conflicts with {DIET['rules'][c.value]['label']}. "
                                                     "Which matters more? Nothing is relaxed until you say."))
                break
    if re.search(r"\ballergic to (?:everything|a lot|lots of things|so many things|most things|almost everything)\b", low):
        b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[],
                                    question="Which foods are you allergic to? I need the specific foods before I can check recipes."))
    if variety is not None and variety.mode == "same" and not meals:
        b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[],
                                    question="I don't keep a record of earlier meals. What did you have, so I can find it (or something like it)?"))


def _clauses(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;!?])\s+|\s*;\s*|,?\s+\bbut\b\s+|,\s+(?=(?:and |also |plus |so )?(?:my|I|we|it|the|dinner|lunch)\b)|"
                     r"\s+and\s+(?=[Mm]y\s|[Oo]ur\s|[Ii]'?m\s|[Ii] am\s|I\s)|,\s+also\s+",
                     text)
    return [p.strip() for p in parts if p and p.strip()]


def _force(clause: str, default: str) -> str:
    if SOFT.search(clause):
        return "soft"
    if HARD.search(clause):
        return "hard"
    return default


def _num(s: str) -> int | None:
    s = s.lower().strip()
    if s.isdigit():
        return int(s)
    return WORDNUM.get(s)


def parse_servings(text: str) -> tuple[int | None, str | None]:
    t = text.lower()
    pats = [r"(?:make that|change (?:it|that) to|actually,? (?:make it|for))\s+(\d+|\w+)\s*(?:servings|people|portions)?",
            r"\bfor " + _NUMW + r"(?!\s*(?:min|mins|minutes|hours?|hrs?|days?|weeks?)\b)\s*(?:people|servings|guests|of us|persons|portions)?\b",
            r"\bfamily of " + _NUMW + r"\b",
            r"\bfor (?:the|all) " + _NUMW + r" of us\b",
            r"\b" + _NUMW + r"\s+(?:cookies|muffins|cupcakes|bars|brownies|pancakes|bowls|plates)\b",
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:servings|people|portions)\b",
            r"\bserves?\s+(\d+|\w+)\b"]
    for p in pats:
        for m in re.finditer(p, t):
            n = _num(m.group(1))
            if n:
                return n, m.group(0)
    m = re.search(r"\bme and (\d+|one|two|three|four|five|six) (?:guests|friends|others|people)\b", t)
    if m and _num(m.group(1)):
        return _num(m.group(1)) + 1, m.group(0)
    m = re.search(r"\bme and (?:my|a) (?:guest|friend|partner|wife|husband)\b", t)
    if m:
        return 2, m.group(0)
    return None, None


DIET_NOUNS = {"gluten": "gluten_free", "wheat": "gluten_free", "dairy": "dairy_free", "lactose": "dairy_free",
              "milk": "dairy_free", "eggs": "egg_free", "egg": "egg_free", "nuts": "nut_free", "peanuts": "nut_free",
              "tree nuts": "nut_free", "peanut": "nut_free", "shellfish": "shellfish_free", "pork": "pork_free",
              "meat": "vegetarian", "animal products": "vegan"}


def _diet_terms(clause: str) -> list[tuple[str, str]]:
    low = clause.lower()
    found, taken = [], []
    for word in sorted(ALIASES, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(word) + r"\b", low):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append(m.span())
            found.append((ALIASES[word], clause[m.start():m.end()]))
    # "can't have gluten", "doesn't eat pork", "avoids dairy", "allergic to tree nuts": a negation verb + a diet noun
    for m in re.finditer(r"\b(?:(?:can'?t|cannot|can not|doesn'?t|don'?t|won'?t|shouldn'?t|mustn'?t)\s+(?:have|eat|do|tolerate|"
                         r"handle)|avoids?|allergic to|intolerant (?:to|of)|free of|off|no|without)\s+(?:any\s+)?"
                         r"(?P<n>" + "|".join(sorted(DIET_NOUNS, key=len, reverse=True)) + r")\b", low):
        if any(a < m.end() and m.start() < b for a, b in taken):
            continue
        taken.append(m.span())
        found.append((DIET_NOUNS[m.group("n")], clause[m.start():m.end()]))
    return found


class _Builder:
    def __init__(self, text: str):
        self.text, self.constraints, self.assumptions, self.clar = text, [], [], []
        self.guests: dict[str, Guest] = {}
        self.unsupported: list[Unsupported] = []

    def add(self, kind, value, force, source, scope=("shared",), note=None, origin="parsed"):
        for c in self.constraints:
            if c.kind == kind and c.value == value:
                if force == "hard" and c.force == "soft":    # stronger wording wins; never weaken
                    c.force, c.source_text = "hard", source
                for s in scope:
                    if s not in c.scope:
                        c.scope.append(s)
                return c
        c = Constraint(id=f"c{len(self.constraints) + 1}", kind=kind, value=value, force=force, scope=list(scope),
                       source_text=source, origin=origin, note=note)
        self.constraints.append(c)
        return c

    def guest(self, label: str) -> str:
        if re.match(r"one of ", label, re.I):
            label = "a guest"
        key = label.lower()
        for g in self.guests.values():
            if g.label.lower() == key:
                return g.id
        gid = f"g{len(self.guests) + 1}"
        self.guests[gid] = Guest(id=gid, label=label)
        return gid


def parse_request(text: str, request_id: str | None = None) -> MealRequest:
    b = _Builder(text)
    meals, variety, spans, hist_notes = _history(text)
    masked = text
    for a, z in spans:                     # meal history is context, not constraints: hide it from the rules below
        masked = masked[:a] + " " * (z - a) + masked[z:]
    servings, s_src = parse_servings(masked)
    meal = next((m for m in MEALS if re.search(r"\b" + m + r"(box(es)?)?\b", masked, re.I)), None)   # "lunchbox" -> lunch
    self_none = bool(SELF_NONE.search(text))
    b.assumptions += hist_notes
    prev_hard: list = []
    for clause in _clauses(masked):
        low = clause.lower()
        before = len(b.constraints)
        gm = re.search(r"\b" + GUEST_WORDS + r"\b", clause, re.I)
        who = b.guest(gm.group(1)) if gm and not re.match(r"^(her|him|they)$", gm.group(1), re.I) else None
        scope = [who] if who else (["me"] if re.search(r"\bI\b|\bI'm\b|\bmy\b", clause) else ["shared"])
        if self_none and re.search(r"\bno (?:dietary )?restrictions\b|fine with anything|eat (?:anything|everything)", low) and not who:
            continue
        for word in UNMODELED:
            if re.search(r"\b" + re.escape(word) + r"\b", low):
                c = b.add("diet", word.replace(" ", "-"), _force(clause, "hard"), clause, scope,
                          note="not in the modeled rule set")
                if not any(u.constraint_id == c.id for u in b.unsupported):
                    b.unsupported.append(Unsupported(id=f"u{len(b.unsupported) + 1}", text=word, force=c.force,
                                                     scope=list(scope), source_text=clause, constraint_id=c.id,
                                                     why="not in the modeled dietary rules: no rule can verify it"))
                b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=c.force == "hard", about=[c.id],
                                            question=f"'{word}' is not in the modeled dietary rules. Which specific "
                                                     "ingredients must be avoided?"))
        for rule, words in _diet_terms(clause):
            force = _force(clause, "hard")
            if force == "hard" and not HARD.search(clause):
                b.assumptions.append(f"'{words}' has no 'must'/'prefer' wording; treated as a requirement")
            c = b.add("diet", rule, force, clause, scope)
            if who and c.id not in b.guests[who].restrictions:
                b.guests[who].restrictions.append(c.id)
        # exclusions: "no mushrooms", "without cilantro", "allergic to sesame", "can't eat X", "hates X"
        for m in re.finditer(r"\b(?:no|without|avoid|allergic to|can'?t eat|cannot eat|hates?|don'?t like|"
                             r"doesn'?t like|dislikes?|skip|hold|out of|ran out of|nothing with|nothing containing|"
                             r"(?:won'?t|doesn'?t|don'?t) eat)\s+(?:the\s+|any\s+)?([a-z][a-z \-]{1,30}?)(?=[,.;!?]|\s+(?:and|or|but|please|for|in|"
                             r"because|since|tonight|so|then|which|use|using|make)\b|$)", low):
            item = FILLER_TAIL.sub("", m.group(1).strip()).strip()
            if item in PRONOUNS:           # "out of butter, so something without it" / "no mushrooms, my friend hates them"
                at = masked.lower().find(low)
                ante = _antecedent(masked[:at + m.start()] if at >= 0 else "", b)
                if not ante:
                    b.assumptions.append(f"'{m.group(0).strip()}': could not tell what '{item}' refers to; ignored")
                    continue
                item = ante
            head = item.split()[0] if item else ""
            if head in NONFOOD_EXCL:
                txt = NONFOOD_EXCL[head]
                if txt not in {u.text for u in b.unsupported}:
                    force = _force(clause, "hard")
                    b.unsupported.append(Unsupported(id=f"u{len(b.unsupported) + 1}", text=txt, force=force, scope=list(scope),
                                                     source_text=clause, why="not a food: no rule can check it"))
                    if force == "hard":
                        b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[],
                                                    question=f"'{txt}' cannot be checked by any rule. Should I treat recipes that "
                                                             "break it as unsuitable by hand, or drop it?"))
                continue
            if NOISE.match(item):
                continue
            if item in DIET_NOUNS and any(c.kind == "diet" and c.value == DIET_NOUNS[item] for c in b.constraints):
                continue                   # "won't eat pork" is already pork_free
            if (any(a in ALIASES and a in low for a in (item, f"no {item}", f"allergic to {item}")) or item in UNMODELED
                    or re.match(r"^(restrictions?|dietary|oven|stove|microwave|blender|more than|longer|time|"
                                r"preference|problem|idea)", item)):
                continue
            item = re.sub(r"\b(the|any|anything|food|in it)\b", "", item).strip()
            if not item:
                continue
            item = re.sub(r"\b(stuff|things)\b", "", item).strip()
            if not item:
                continue
            soft = bool(re.match(r"(hates?|don'?t like|doesn'?t like|dislikes?)", m.group(0)))
            c = b.add("exclude_ingredient", item, "soft" if soft and not HARD.search(clause.replace(m.group(0), "")) else "hard",
                      clause, scope)
            if who and c.force == "hard" and c.id not in b.guests[who].restrictions:
                b.guests[who].restrictions.append(c.id)
        for m in re.finditer(r"\b(oven|stove|microwave|blender)\s+(?:is|'s)\s+(?:broken|out|dead|busted|not working|on the fritz)\b|"
                             r"\b(oven|stove|microwave|blender)\s+(?:doesn'?t|does not|won'?t) work\b", low):
            eq = m.group(1) or m.group(2)
            b.add("avoid_equipment", "stovetop" if eq == "stove" else eq, "hard", clause, scope)
        for m in re.finditer(r"\b(?:no|without( an?)?|don'?t have an?|can'?t use the|broken)\s+(oven|stove|microwave|blender)\b|"
                             r"\b(stovetop|stove-top) only\b|\bonly (?:a |the )?(stovetop|stove)\b", low):
            eq = m.group(2) or ("oven" if (m.group(3) or m.group(4)) else None)
            if eq:
                b.add("avoid_equipment", eq, "hard", clause, scope)
        for p in PROTEINS:
            if re.search(r"\b" + p + r"\b(?!-free| free|(?: and [a-z]+)? (?:are|is) (?:fine|ok|okay|allowed)| allerg)", low) and not re.search(
                    r"\b(no|without|allergic to|can'?t eat|hates?|avoid|skip|hold|out of|won'?t eat|doesn'?t eat|don'?t eat|"
                    r"nothing with)\s+(?:\w+\s+)?" + p + r"\b", low):
                value = "egg" if p in ("eggs", "egg") else p
                mandatory = re.search(r"\b(must|has to|have to|needs? to|required?)\b.{0,30}\b" + p + r"\b|\b" + p +
                                      r"\b.{0,20}\b(is a must|is required|mandatory)\b", low)
                if mandatory and not SOFT.search(clause):
                    b.add("require_ingredient", value, "hard", clause, scope)
                else:
                    b.add("protein", value, "soft", clause, scope)
                    if not SOFT.search(clause):
                        b.assumptions.append(f"'{p}' treated as a preference; say it must be included to make it mandatory")
        for cu in CUISINES:
            if re.search(r"\b" + cu + r"\b", low):
                hard = re.search(r"\b(?:must|has to|have to|needs? to) be\b(?:\s+\w+){0,2}\s+" + cu + r"\b|\b" + cu +
                                 r"\b.{0,20}\b(?:is a must|is required|only)\b", low)
                b.add("cuisine", cu, "hard" if hard and not SOFT.search(clause) else "soft", clause, scope)
        for d in DISHES:
            if re.search(r"\b" + re.escape(d) + r"\b", low):
                b.add("dish", d.replace("-", " ").replace("omelette", "omelet"), "soft", clause, scope)
        m = re.search(r"\b(?:(?:i|we) (?:only )?(?:have|'ve got|got)(?: about)?|under|less than|within|in|at most|no more than|max(?:imum)?|(?:can'?t|cannot|shouldn'?t|"
                      r"must not|not|never) (?:take |be |last )?(?:any )?(?:more|longer) than)\s+(\d+)\s*(?:min|mins|minutes)\b", low) \
            or re.search(r"\b(\d+)[- ]minutes?\b", low)
        hm = None if m else re.search(
            r"\b(?:(?:i|we) (?:only )?(?:have|'ve got|got)(?: about)?|under|less than|within|in|at most|no more than|max(?:imum)?|(?:can'?t|cannot|shouldn'?t|must not|not|never)"
            r" (?:take |be |last )?(?:any )?(?:more|longer) than)\s+(an hour and a half|half an hour|an|a|one|two|three|"
            r"\d+(?:\.\d+)?)\s*(?:hours?|hrs?)?\b(?:(?<=hour)|(?<=half)|\s*(?:hours?|hrs?)\b)", low)
        if not m and not hm:               # "an hour is fine", "45 minutes is plenty"
            fm = re.search(r"\b(an hour and a half|half an hour|an hour|\d+ (?:min|mins|minutes)|\d+(?:\.\d+)? hours?) "
                           r"(?:is|are|would be) (?:fine|ok|okay|enough|plenty|good)\b", low)
            if fm:
                v = fm.group(1)
                mins = {"an hour and a half": 90, "half an hour": 30, "an hour": 60}.get(v) or (
                    int(v.split()[0]) if "min" in v else round(float(v.split()[0]) * 60))
                m = None
                hm = None
                limit_fine = (fm.group(0), str(mins))
            else:
                limit_fine = None
        else:
            limit_fine = None
        limit = (m.group(0), m.group(1)) if m else limit_fine
        if hm:
            words = {"an hour and a half": 90, "half an hour": 30, "an": 60, "a": 60, "one": 60, "two": 120, "three": 180}
            v = hm.group(1)
            limit = (hm.group(0), str(words[v] if v in words else round(float(v) * 60)))
        if limit:
            seg = next((x for x in re.split(r",\s*", clause) if limit[0] in x.lower()), clause)
            f = _force(seg, "hard")
            if f == "hard" and not re.search(r"\b(must|has to|needs?|no more than|at most|max(?:imum)?|can'?t|cannot|not)\b", low):
                b.assumptions.append(f"'{limit[0]}' treated as a time limit; say 'ideally' to make it a preference")
            tc = b.add("max_time", limit[1], f, clause, scope)
            tc.comparison = time_comparison(seg)
        elif re.search(r"\b(quick|fast|weeknight)\b", low):
            b.add("max_time", "30", "soft", clause, scope, note="'quick' read as about 30 minutes")
            b.assumptions.append("'quick' read as a soft limit of about 30 minutes total time")
        # "no shellfish, my husband is allergic": a guest clause with no restriction of its own owns the previous one's
        if who and len(b.constraints) == before and re.search(r"\b(allergic|allergy|intolerant|celiac|can'?t (?:eat|have))\b", low):
            for c in prev_hard:
                if who not in c.scope:
                    c.scope = [s_ for s_ in c.scope if s_ != "shared"] + [who]
                if c.id not in b.guests[who].restrictions:
                    b.guests[who].restrictions.append(c.id)
        prev_hard = [c for c in b.constraints[before:] if c.force == "hard"] or prev_hard
    _diet_exceptions(masked, b)
    _descriptors(masked, b)
    _use_up(masked, b)
    _contradictions(text, b, variety, meals)
    if self_none:
        b.guests.setdefault("me", Guest(id="me", label="I", restrictions=[]))
    if servings is None:
        b.assumptions.append("servings not stated: amounts are checked against each recipe's own yield")
    if any(g.restrictions for g in b.guests.values()):
        b.assumptions.append("one shared meal: every guest's hard restrictions apply to it")
    _conflicts(b)
    rid = request_id or "req_" + hashlib.sha256(text.encode()).hexdigest()[:8]
    return MealRequest(id=rid, text=text, meal=meal, servings=servings, servings_source=s_src,
                       guests=list(b.guests.values()), constraints=b.constraints, assumptions=list(dict.fromkeys(b.assumptions)),
                       clarifications=b.clar, unsupported=b.unsupported, recent_meals=meals, variety=variety)


CONFLICTS = {("vegetarian", "require_ingredient"): {"chicken", "beef", "pork", "fish", "salmon", "shrimp", "turkey", "lamb"},
             ("vegan", "require_ingredient"): {"chicken", "beef", "pork", "fish", "salmon", "shrimp", "turkey", "lamb", "egg"},
             ("egg_free", "require_ingredient"): {"egg"}, ("pork_free", "require_ingredient"): {"pork"},
             ("shellfish_free", "require_ingredient"): {"shrimp"}}


def _conflicts(b: _Builder) -> None:
    diets = [c for c in b.constraints if c.kind == "diet" and c.force == "hard"]
    reqs = [c for c in b.constraints if c.kind == "require_ingredient" and c.force == "hard"]
    excl = [c for c in b.constraints if c.kind == "exclude_ingredient" and c.force == "hard"]
    for d in diets:
        for r in reqs:
            if r.value in CONFLICTS.get((d.value, "require_ingredient"), set()):
                b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[d.id, r.id],
                                            question=f"'{d.value}' and 'must include {r.value}' cannot both hold. "
                                                     "Which one should change? Nothing is relaxed until you say."))
    for e in excl:
        for r in reqs:
            if e.value.rstrip("s") == r.value.rstrip("s"):
                b.clar.append(Clarification(id=f"q{len(b.clar) + 1}", blocking=True, about=[e.id, r.id],
                                            question=f"'{r.value}' is both required and excluded. Which is it?"))


def update_request(req: MealRequest, followup: str) -> MealRequest:
    """A conversational correction ("Actually, make that four servings"). Everything not mentioned persists;
    new constraints are added; a hard constraint is never dropped by an update (that needs an explicit removal)."""
    new = parse_request(followup)
    out = req.model_copy(deep=True)
    out.history.append(followup)
    if new.servings is not None:
        out.servings, out.servings_source = new.servings, new.servings_source
        out.assumptions = [a for a in out.assumptions if not a.startswith("servings not stated")]
    correcting = bool(re.search(r"\b(actually|instead|change(?: of plan)?|switch|rather|make it|no wait|scratch that|"
                                r"never ?mind|skip|forget)\b", followup, re.I))
    for kind in ("max_time", "cuisine", "dish", "protein"):
        newv = [c for c in new.constraints if c.kind == kind]
        if not newv:
            continue
        olds = [c for c in out.constraints if c.kind == kind and (c.value, c.force) not in {(n.value, n.force) for n in newv}]
        if kind == "max_time" or (correcting and all(o.force == "soft" for o in olds)):
            for o in olds:      # the person changed their own limit/preference: replace it, and say so
                out.constraints.remove(o)
                out.assumptions.append(f"{kind} {o.value} replaced by {', '.join(n.value for n in newv)} (your correction: "
                                       f"'{followup}')")
    for c in [c for c in new.constraints if c.kind == "exclude_ingredient"]:
        for o in [o for o in out.constraints if o.kind in ("protein", "require_ingredient", "dish")
                  and (o.value.rstrip("s") == c.value.rstrip("s") or o.value.rstrip("s") in c.value)]:
            out.constraints.remove(o)
            out.assumptions.append(f"'{o.value}' removed: you now said '{c.source_text}'")
    known = {(c.kind, c.value): c for c in out.constraints}
    for c in new.constraints:
        old = known.get((c.kind, c.value))
        if old is None:
            out.constraints.append(c.model_copy(update={"id": f"c{len(out.constraints) + 1}"}))
        elif c.force == "hard" and old.force == "soft":
            old.force, old.source_text = "hard", c.source_text
    for q in new.clarifications:
        out.clarifications.append(q.model_copy(update={"id": f"q{len(out.clarifications) + 1}"}))
    for u in new.unsupported:
        if u.text.lower() not in {x.text.lower() for x in out.unsupported}:
            out.unsupported.append(u.model_copy(update={"id": f"u{len(out.unsupported) + 1}"}))
    for rm in new.recent_meals:
        out.recent_meals.append(rm)
    if new.variety:
        if out.variety and out.variety.mode == new.variety.mode == "different":
            out.variety = out.variety.model_copy(update={
                "avoid": list(dict.fromkeys(out.variety.avoid + new.variety.avoid)),
                "force": "hard" if "hard" in (out.variety.force, new.variety.force) else "soft",
                "source_text": out.variety.source_text + "; " + new.variety.source_text,
                "inferred": out.variety.inferred and new.variety.inferred})
        else:
            out.variety = new.variety
    if out.variety and out.variety.mode == "different" and not out.variety.avoid and out.recent_meals:
        out.variety.avoid = list(dict.fromkeys(v for rm in out.recent_meals for v in (rm.cuisine, rm.dish) if v))
    out.assumptions += [a for a in new.assumptions if a not in out.assumptions and not a.startswith("servings not stated")]
    _drop_conflicting_prefs(out)
    for g in new.guests:
        if g.label.lower() not in {x.label.lower() for x in out.guests}:
            out.guests.append(g.model_copy(update={"id": f"g{len(out.guests) + 1}"}))
    return out


MEATY = {"chicken", "beef", "pork", "fish", "salmon", "shrimp", "turkey", "lamb"}


def _drop_conflicting_prefs(req: MealRequest) -> None:
    """A soft protein that a hard diet rules out ('chicken dinner' then 'my guest is vegetarian') is dropped and said."""
    diets = {c.value for c in req.hard() if c.kind == "diet"}
    banned = (MEATY if diets & {"vegetarian", "vegan"} else set()) | ({"egg"} if diets & {"vegan", "egg_free"} else set()) \
        | ({"pork"} if "pork_free" in diets else set()) | ({"shrimp"} if "shellfish_free" in diets else set())
    for c in [c for c in req.constraints if c.kind == "protein" and c.force == "soft" and c.value in banned]:
        req.constraints.remove(c)
        req.assumptions.append(f"preference '{c.value}' dropped: it conflicts with a hard requirement ({', '.join(sorted(diets))})")


def apply_structured(req: MealRequest, items: list[dict]) -> MealRequest:
    """Structured clarifications from the UI/CLI: [{kind, value, force}] added with origin 'clarification'.
    Answering a blocking question removes it."""
    out = req.model_copy(deep=True)
    for it in items:
        if it.get("answers"):
            out.clarifications = [q for q in out.clarifications if q.id != it["answers"]]
        if it.get("kind"):
            out.constraints.append(Constraint(id=f"c{len(out.constraints) + 1}", kind=it["kind"], value=str(it["value"]),
                                              force=it.get("force", "hard"), scope=it.get("scope", ["shared"]),
                                              source_text=it.get("source_text", "structured input"), origin="clarification"))
    return out


class RequestParser:
    """Interface for an LLM request parser: parse(text) -> MealRequest. merge_parsed keeps the rules' result as
    the floor."""

    def parse(self, text: str) -> MealRequest:          # pragma: no cover - interface
        raise NotImplementedError


def merge_parsed(rules: MealRequest, llm: MealRequest) -> MealRequest:
    out = rules.model_copy(deep=True)
    known = {(c.kind, c.value): c for c in out.constraints}
    for c in llm.constraints:
        old = known.get((c.kind, c.value))
        if old is None:
            out.constraints.append(c.model_copy(update={"id": f"c{len(out.constraints) + 1}", "origin": "llm"}))
        elif c.force == "hard" and old.force == "soft":
            old.force = "hard"
            old.note = (old.note or "") + " strengthened by the LLM parser"
    out.clarifications += [q.model_copy(update={"id": f"q{len(out.clarifications) + i + 1}"})
                           for i, q in enumerate(llm.clarifications)]
    have_u = {u.text.lower() for u in out.unsupported}
    for u in llm.unsupported:
        if u.text.lower() not in have_u:
            out.unsupported.append(u.model_copy(update={"id": f"u{len(out.unsupported) + 1}"}))
    if out.servings is None and llm.servings is not None:
        out.servings, out.servings_source = llm.servings, "llm parser"
    return out


_INCLUSIVE = re.compile(r"\b(or less|or under|or fewer|at most|at the most|no more than|no longer than|max(?:imum)?|up to|tops|within)\b", re.I)
_STRICT = re.compile(r"\b(under|less than|fewer than|below|shorter than)\b", re.I)


def time_comparison(text: str) -> str:
    """How a stated time limit compares: 'under 15' is strict ('under'); '15 or less', 'at most 15', 'within 15',
    'in 15 minutes' are inclusive ('at_most'). Only the wording decides; no default threshold is ever invented."""
    t = text or ""
    if _INCLUSIVE.search(t):
        return "at_most"
    return "under" if _STRICT.search(t) else "at_most"
