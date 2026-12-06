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
from .contracts import Clarification, Constraint, Guest, MealRequest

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
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "a couple": 2, "couple": 2}
GUEST_WORDS = r"(my (?:guest|friend|wife|husband|partner|son|daughter|kid|mom|dad|mother|father|roommate|sister|" \
              r"brother|boss|colleague)s?|(?:a|one|the) guests?|(?:the )?kids|everyone else|her|him|they)"
SELF_NONE = re.compile(r"\bI (?:have|'ve got) no (?:dietary )?restrictions\b|\bI(?:'m| am) fine with anything\b|"
                       r"\bI eat (?:anything|everything)\b", re.I)


def _clauses(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;!?])\s+|\s*;\s*|,?\s+\bbut\b\s+|,\s+(?=(?:and |also |plus )?(?:my|I|we|it|the|dinner|lunch)\b)",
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
            r"\bfor (\d+|one|two|three|four|five|six|seven|eight|nine|ten|a couple)\s*(?:people|servings|guests|of us|persons|portions)?\b",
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


def _diet_terms(clause: str) -> list[tuple[str, str]]:
    low = clause.lower()
    found, taken = [], []
    for word in sorted(ALIASES, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(word) + r"\b", low):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append(m.span())
            found.append((ALIASES[word], clause[m.start():m.end()]))
    return found


class _Builder:
    def __init__(self, text: str):
        self.text, self.constraints, self.assumptions, self.clar = text, [], [], []
        self.guests: dict[str, Guest] = {}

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
        key = label.lower()
        for g in self.guests.values():
            if g.label.lower() == key:
                return g.id
        gid = f"g{len(self.guests) + 1}"
        self.guests[gid] = Guest(id=gid, label=label)
        return gid


def parse_request(text: str, request_id: str | None = None) -> MealRequest:
    b = _Builder(text)
    servings, s_src = parse_servings(text)
    meal = next((m for m in MEALS if re.search(r"\b" + m + r"\b", text, re.I)), None)
    self_none = bool(SELF_NONE.search(text))
    for clause in _clauses(text):
        low = clause.lower()
        gm = re.search(r"\b" + GUEST_WORDS + r"\b", clause, re.I)
        who = b.guest(gm.group(1)) if gm and not re.match(r"^(her|him|they)$", gm.group(1), re.I) else None
        scope = [who] if who else (["me"] if re.search(r"\bI\b|\bI'm\b|\bmy\b", clause) else ["shared"])
        if self_none and re.search(r"\bno (?:dietary )?restrictions\b|fine with anything|eat (?:anything|everything)", low) and not who:
            continue
        for word in UNMODELED:
            if re.search(r"\b" + re.escape(word) + r"\b", low):
                c = b.add("diet", word.replace(" ", "-"), _force(clause, "hard"), clause, scope,
                          note="not in the modeled rule set")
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
                             r"doesn'?t like|dislikes?)\s+([a-z][a-z \-]{1,30}?)(?=[,.;!?]|\s+(?:and|or|but|please|for|in|"
                             r"because|since|tonight)\b|$)", low):
            item = m.group(1).strip()
            if (item in ALIASES or f"no {item}" in ALIASES or f"allergic to {item}" in ALIASES or item in UNMODELED
                    or re.match(r"^(restrictions?|dietary|oven|stove|microwave|blender|more than|longer|time|"
                                r"preference|problem|idea)", item)):
                continue
            item = re.sub(r"\b(the|any|anything|food|in it)\b", "", item).strip()
            if not item:
                continue
            soft = bool(re.match(r"(hates?|don'?t like|doesn'?t like|dislikes?)", m.group(0)))
            c = b.add("exclude_ingredient", item, "soft" if soft and not HARD.search(clause.replace(m.group(0), "")) else "hard",
                      clause, scope)
            if who and c.force == "hard" and c.id not in b.guests[who].restrictions:
                b.guests[who].restrictions.append(c.id)
        for m in re.finditer(r"\b(?:no|without( an?)?|don'?t have an?|can'?t use the|broken)\s+(oven|stove|microwave|blender)\b|"
                             r"\b(stovetop|stove-top) only\b|\bonly (?:a |the )?(stovetop|stove)\b", low):
            eq = m.group(2) or ("oven" if (m.group(3) or m.group(4)) else None)
            if eq:
                b.add("avoid_equipment", eq, "hard", clause, scope)
        for p in PROTEINS:
            if re.search(r"\b" + p + r"\b", low) and not re.search(r"\b(no|without|allergic to|can'?t eat|hates?|"
                                                                    r"avoid)\s+(?:\w+\s+)?" + p + r"\b", low):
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
        m = re.search(r"\b(?:under|less than|within|in|at most|no more than|max(?:imum)?|(?:can'?t|cannot|shouldn'?t|"
                      r"must not|not|never) (?:take |be |last )?(?:any )?(?:more|longer) than)\s+(\d+)\s*(?:min|mins|minutes)\b", low) \
            or re.search(r"\b(\d+)[- ]minutes?\b", low)
        hm = None if m else re.search(
            r"\b(?:under|less than|within|in|at most|no more than|max(?:imum)?|(?:can'?t|cannot|shouldn'?t|must not|not|never)"
            r" (?:take |be |last )?(?:any )?(?:more|longer) than)\s+(an hour and a half|half an hour|an|a|one|two|three|"
            r"\d+(?:\.\d+)?)\s*(?:hours?|hrs?)?\b(?:(?<=hour)|(?<=half)|\s*(?:hours?|hrs?)\b)", low)
        limit = (m.group(0), m.group(1)) if m else None
        if hm:
            words = {"an hour and a half": 90, "half an hour": 30, "an": 60, "a": 60, "one": 60, "two": 120, "three": 180}
            v = hm.group(1)
            limit = (hm.group(0), str(words[v] if v in words else round(float(v) * 60)))
        if limit:
            f = _force(clause, "hard")
            if f == "hard" and not re.search(r"\b(must|has to|needs?|no more than|at most|max(?:imum)?|can'?t|cannot|not)\b", low):
                b.assumptions.append(f"'{limit[0]}' treated as a time limit; say 'ideally' to make it a preference")
            b.add("max_time", limit[1], f, clause, scope)
        elif re.search(r"\b(quick|fast|weeknight)\b", low):
            b.add("max_time", "30", "soft", clause, scope, note="'quick' read as about 30 minutes")
            b.assumptions.append("'quick' read as a soft limit of about 30 minutes total time")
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
                       clarifications=b.clar)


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
    known = {(c.kind, c.value): c for c in out.constraints}
    for c in new.constraints:
        old = known.get((c.kind, c.value))
        if old is None:
            out.constraints.append(c.model_copy(update={"id": f"c{len(out.constraints) + 1}"}))
        elif c.force == "hard" and old.force == "soft":
            old.force, old.source_text = "hard", c.source_text
    for q in new.clarifications:
        out.clarifications.append(q.model_copy(update={"id": f"q{len(out.clarifications) + 1}"}))
    for g in new.guests:
        if g.label.lower() not in {x.label.lower() for x in out.guests}:
            out.guests.append(g.model_copy(update={"id": f"g{len(out.guests) + 1}"}))
    return out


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
    if out.servings is None and llm.servings is not None:
        out.servings, out.servings_source = llm.servings, "llm parser"
    return out
