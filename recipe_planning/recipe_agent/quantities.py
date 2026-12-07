"""Amounts and units. Conversions only within one family (mass, volume, or the same count unit). No density
tables: cups of flour never become grams. A missing amount is None (unknown), never zero or "enough".
"""
from __future__ import annotations
import re
from fractions import Fraction
from .contracts import Quantity

MASS = {"g": 1.0, "gram": 1.0, "grams": 1.0, "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
        "oz": 28.3495, "ounce": 28.3495, "ounces": 28.3495, "lb": 453.592, "lbs": 453.592, "pound": 453.592,
        "pounds": 453.592}
VOLUME = {"ml": 1.0, "milliliter": 1.0, "milliliters": 1.0, "millilitre": 1.0, "l": 1000.0, "liter": 1000.0,
          "liters": 1000.0, "litre": 1000.0, "tsp": 4.92892, "teaspoon": 4.92892, "teaspoons": 4.92892,
          "tbsp": 14.7868, "tbs": 14.7868, "tablespoon": 14.7868, "tablespoons": 14.7868, "cup": 236.588,
          "cups": 236.588, "c": 236.588, "fl oz": 29.5735, "pint": 473.176, "pints": 473.176, "quart": 946.353,
          "quarts": 946.353}
# count units that only compare with themselves ("2 cans" vs "1 can"); plain "2 eggs" is unit "count"
COUNT_UNITS = {"can": "can", "cans": "can", "clove": "clove", "cloves": "clove", "slice": "slice", "slices": "slice",
               "stick": "stick", "sticks": "stick", "bunch": "bunch", "bunches": "bunch", "head": "head",
               "heads": "head", "package": "package", "packages": "package", "pkg": "package", "jar": "jar",
               "jars": "jar", "sprig": "sprig", "sprigs": "sprig", "stalk": "stalk", "stalks": "stalk",
               "piece": "piece", "pieces": "piece", "fillet": "fillet", "fillets": "fillet", "breast": "breast",
               "breasts": "breast", "thigh": "thigh", "thighs": "thigh", "inch": "inch", "inches": "inch"}
VAGUE = re.compile(r"\b(to taste|pinch|dash|as needed|for garnish|for serving|a little|splash|drizzle|handful)\b", re.I)
SIZE_WORDS = r"(?:large|medium|small|extra[- ]large|heaping|scant|level|whole)"
_UNICODE = {"¼": "1/4", "½": "1/2", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_NUM = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "twelve": 12, "a": 1, "an": 1, "half": 0.5}


def _num(s: str) -> float:
    s = s.strip()
    if " " in s:
        whole, frac = s.split(None, 1)
        return float(whole) + float(Fraction(frac))
    return float(Fraction(s)) if "/" in s else float(s)


def _unit_pattern() -> str:
    names = sorted(set(MASS) | set(VOLUME) | set(COUNT_UNITS), key=len, reverse=True)
    return r"(?:" + "|".join(re.escape(n) for n in names) + r")\.?"


_UNIT = _unit_pattern()
_LEAD = re.compile(r"^\s*[-•*]?\s*(?:about|approx\.?|approximately|roughly)?\s*(?P<num>" + _NUM + r")"
                   r"(?:\s*(?:-|–|to)\s*(?P<num2>" + _NUM + r"))?\s*(?:" + SIZE_WORDS + r"\s+)?"
                   r"(?:(?P<unit>" + _UNIT + r")\b)?", re.I)
_WORD_LEAD = re.compile(r"^\s*[-•*]?\s*(?P<w>one|two|three|four|five|six|seven|eight|nine|ten|twelve|a|an|half)\s+"
                        r"(?:" + SIZE_WORDS + r"\s+)?(?:(?P<unit>" + _UNIT + r")\b)?", re.I)


def canonical_unit(u: str | None) -> tuple[str | None, float]:
    """unit word -> (canonical unit, factor to it)."""
    if not u:
        return "count", 1.0
    k = u.lower().rstrip(".")
    if k in MASS:
        return "g", MASS[k]
    if k in VOLUME:
        return "ml", VOLUME[k]
    if k in COUNT_UNITS:
        return COUNT_UNITS[k], 1.0
    return None, 1.0


def parse_quantity(line: str) -> Quantity:
    """'2 cups flour' -> 473.2 ml; '3 large eggs' -> 3 count; 'salt to taste' -> None (vague);
    '1 (14 oz) can chickpeas' -> 1 can. A range takes its upper bound (the amount needed to be safe)."""
    s = line
    for k, v in _UNICODE.items():
        s = s.replace(k, " " + v)
    s = re.sub(r"(\d)\s+(\d/\d)", r"\1 \2", s)
    s = re.sub(r"\([^)]*\)", " ", s)             # "(14 oz)" is a package size, the count is outside
    s = re.sub(r"\s+", " ", s).strip()
    m = _LEAD.match(s)
    if m:
        amount = _num(m.group("num2") or m.group("num"))
        unit, f = canonical_unit(m.group("unit"))
        if unit is None:
            return Quantity(amount=None, unit=None, raw=line.strip())
        return Quantity(amount=round(amount * f, 3), unit=unit, raw=line.strip())
    m = _WORD_LEAD.match(s)
    if m and not VAGUE.search(s):
        unit, f = canonical_unit(m.group("unit"))
        return Quantity(amount=round(_WORDNUM[m.group("w").lower()] * f, 3), unit=unit, raw=line.strip())
    return Quantity(amount=None, unit=None, raw=line.strip())


def is_vague(line: str) -> bool:
    return bool(VAGUE.search(line))


def parse_kitchen_quantity(spec: str | float | int | None) -> Quantity | None:
    """Snapshot amounts: 6, '500 g', '2 cans', '250 ml'. None stays None (amount unknown)."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        return Quantity(amount=float(spec), unit="count", raw=str(spec))
    q = parse_quantity(str(spec))
    return q


from pathlib import Path as _P
import yaml as _yaml
DENSITY = _yaml.safe_load((_P(__file__).resolve().parent / "rules" / "densities.yaml").read_text())


def _convert(q: Quantity, unit: str, name: str | None) -> Quantity | None:
    """g <-> ml through the reviewed density table, for listed ingredient names only."""
    d = DENSITY["g_per_ml"].get((name or "").lower())
    if d is None or q.amount is None or {q.unit, unit} != {"g", "ml"}:
        return None
    amt = q.amount * d if q.unit == "ml" else q.amount / d
    return Quantity(amount=round(amt, 3), unit=unit, raw=q.raw)


def fact_factors(unit_facts) -> list[tuple[str, str, float, str]]:
    """Explicit per-item unit facts -> [(unit_a, unit_b, units of b per unit of a, label)], both directions."""
    out = []
    for f in unit_facts or []:
        a = parse_quantity(f"{f.amount:g} {f.unit}")
        b = parse_quantity(f"{f.equals:g} {f.equals_unit}")
        if not (a.amount and b.amount and a.unit and b.unit) or a.unit == b.unit:
            continue
        label = f"{f.amount:g} {f.unit} = {f.equals:g} {f.equals_unit} ({f.source})"
        out += [(a.unit, b.unit, b.amount / a.amount, label), (b.unit, a.unit, a.amount / b.amount, label)]
    return out


def _convert_facts(q: Quantity, unit: str, factors) -> tuple[Quantity, list[str]] | None:
    """Convert through stated facts only (at most two steps, e.g. clove -> g -> ml with two facts)."""
    frontier = [(q.unit, q.amount, [])]
    for _ in range(2):
        nxt = []
        for u, amt, used in frontier:
            for a, b, k, label in factors:
                if a == u and label not in used:
                    if b == unit:
                        return Quantity(amount=round(amt * k, 3), unit=unit, raw=q.raw), used + [label]
                    nxt.append((b, amt * k, used + [label]))
        frontier = nxt
    return None


def compare(need: Quantity, have: Quantity | None, scale: float | None, name: str | None = None,
            unit_facts=None) -> tuple[str, str]:
    """-> (verdict, explanation). verdict: pass | fail | unknown. `name` enables the reviewed g<->ml table;
    `unit_facts` are the kitchen item's explicit unit facts (contracts.UnitFact)."""
    if need.amount is None:
        return "unknown", "the recipe states no amount"
    if scale is None:
        return "unknown", "the recipe's yield is unknown, so the amount for the requested servings is unknown"
    if have is None or have.amount is None:
        return "unknown", "the kitchen amount is not known"
    amount = need.amount * scale
    note = ""
    if need.unit != have.unit and (conv := _convert(have, need.unit, name)) is not None:
        note = f" (converted with densities.yaml {DENSITY['version']}: {name})"
        have = conv
    if need.unit != have.unit and unit_facts and (cf := _convert_facts(have, need.unit, fact_factors(unit_facts))):
        orig = fmt(have.amount, have.unit)
        have, used = cf
        note = f" ({orig}, converted with the kitchen's stated fact: {'; '.join(used)})"
    if need.unit != have.unit:
        return "unknown", (f"needs {fmt(amount, need.unit)} but the kitchen lists {fmt(have.amount, have.unit)}; "
                           "no conversion between these units without a density or size")
    if have.amount + 1e-9 >= amount:
        return "pass", f"needs {fmt(amount, need.unit)}, kitchen has {fmt(have.amount, have.unit)}{note}"
    return "fail", f"needs {fmt(amount, need.unit)}, kitchen has {fmt(have.amount, have.unit)}{note} (short {fmt(amount - have.amount, need.unit)})"


def fmt(amount: float | None, unit: str | None) -> str:
    if amount is None:
        return "an unknown amount"
    a = f"{amount:.0f}" if abs(amount - round(amount)) < 0.05 else f"{amount:.1f}"
    if unit == "count" or unit is None:
        return a
    return f"{a} {unit}"


def parse_servings(raw) -> tuple[float | None, str | None]:
    """recipeYield '4 servings' / ['4', '4 servings'] / 'Serves 2-3' / 'Makes 12' -> lower bound of a range."""
    if raw is None:
        return None, None
    if isinstance(raw, list):
        raw = next((x for x in raw if isinstance(x, str) and re.search(r"\d", x)), raw[0] if raw else None)
        if raw is None:
            return None, None
    s = str(raw)
    m = re.search(r"(\d+)(?:\s*(?:-|–|to)\s*\d+)?", s)
    return (float(m.group(1)), s) if m else (None, s)


def parse_iso_minutes(raw: str | None) -> float | None:
    """ISO 8601 duration 'PT1H30M' -> 90."""
    if not raw or not isinstance(raw, str):
        return None
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", raw.strip())
    if not m or not any(m.groups()):
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return d * 1440 + h * 60 + mi + s / 60
