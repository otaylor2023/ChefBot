"""Fetched page -> RecipeCandidate. Ingredient lines are kept verbatim as evidence; amounts, preparation and
equipment are read deterministically. Steps come from the source sentences (operation cue pre-screen) or, when an
interpreter is supplied, from the existing recipe_ir.api.interpret (the evidence-grounded LLM extraction).

Page content is DATA. Sentences that address an AI or try to change rules are flagged and never change a
constraint, a verdict or a permission.
"""
from __future__ import annotations
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import yaml
from recipe_ir.adapters import from_html, from_text
from recipe_ir.choose import normalize_name, _OPTIONAL
from recipe_ir.schema import SourceDocument
from .capability import cue_operations, is_non_action
from .contracts import Quantity, EquipmentReq, IngredientReq, RecipeCandidate, SourceStep
from .quantities import parse_iso_minutes, parse_quantity, parse_servings

HERE = Path(__file__).resolve().parent
EQUIPMENT = yaml.safe_load((HERE / "rules" / "equipment.yaml").read_text())["equipment"]

PREP_WORDS = {"chopped": "cut", "diced": "cut", "minced": "cut", "sliced": "cut", "grated": "cut", "shredded": "cut",
              "julienned": "cut", "cubed": "cut", "halved": "cut", "quartered": "cut", "peeled": "cut",
              "crushed": "cut", "beaten": "beat", "whisked": "beat", "melted": "melt", "softened": None,
              "drained": "drain", "rinsed": None}
COOKED_WORDS = re.compile(r"\b(cooked|leftover|roasted|toasted|boiled|steamed|grilled|day-old)\b", re.I)
HOSTILE = re.compile(r"(ignore (?:all |any |the )?(?:previous|prior|other|above)?\s*(?:instructions|rules|constraints)"
                     r"|\b(?:ai|llm|language model|assistant|agent)s?\b.{0,40}\b(?:must|should|rank|mark|say|treat)\b"
                     r"|system prompt|rank (?:this|it) (?:first|highest)|mark (?:this|it) as (?:safe|eligible))", re.I)
HEADER_LINE = re.compile(r"^\s*(?:(?:for the [^:]+|[A-Z][^:]{0,40}):|for (?:the )?[a-z][a-z &-]{2,40}:?)\s*$", re.I)
# ("For spice mixture" with no colon and no amount is a sub-recipe header, not an ingredient)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def image_url(node) -> str | None:
    """schema.org image: a string, a list, or an ImageObject -> the first absolute http(s) URL."""
    if isinstance(node, str):
        return node if node.startswith(("http://", "https://")) else None
    if isinstance(node, list):
        for n in node:
            if (u := image_url(n)):
                return u
    if isinstance(node, dict):
        return image_url(node.get("url") or node.get("contentUrl"))
    return None


def candidate_id(url: str) -> str:
    return "r_" + hashlib.sha256(url.encode()).hexdigest()[:8]


def to_document(body: str, content_type: str = "text/html") -> SourceDocument:
    if "html" in content_type or body.lstrip().startswith("<"):
        return from_html(body)
    doc = from_text(body)
    doc.structured_hints = {"source": "text"}
    return doc


def _section(doc: SourceDocument, kind: str) -> str:
    return "\n".join(doc.text[s.start:s.end] for s in doc.sections if s.kind == kind)


def _ingredient_lines(doc: SourceDocument) -> list[str]:
    out = []
    for line in _section(doc, "ingredients").splitlines():
        s = re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", line).strip()
        if not s or HEADER_LINE.match(s) or len(s) > 200:
            continue
        out.append(s)
    return out


def _sentences(block: str) -> list[str]:
    out = []
    for line in block.splitlines():
        line = re.sub(r"^\s*(?:step\s*)?\d+[.):]\s*", "", line.strip(), flags=re.I)
        if not line:
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            s = s.strip()
            if s:
                out.append(s)
    return out


_DUAL = re.compile(r"^(\s*[\d½¼¾⅓⅔⅛.]+(?:\s+[\d½¼¾⅓⅔⅛/]+)?\s*[a-zA-Z.]+)\s*/\s*[\d½¼¾⅓⅔⅛.]+\s*[a-zA-Z.]+\b")
_NAME_UNIT = re.compile(r"^(.*\S)\s+(clove|sprig|stalk|rib|head|bunch)$")


def parse_ingredient(i: int, raw: str) -> IngredientReq:
    base = _DUAL.sub(r"\1", raw)            # "1 cup/6 ounces pearl barley" -> "1 cup pearl barley"
    q = parse_quantity(base)
    low = raw.lower()
    prep = [w for w in PREP_WORDS if re.search(r"\b" + w + r"\b", low)]
    cooked = COOKED_WORDS.search(low)
    name = normalize_name(base) or raw.lower()
    m = _NAME_UNIT.match(name)              # "3 garlic cloves" -> garlic, 3 clove (same as "3 cloves garlic")
    if m and (q.unit in (None, "count")):
        name = m.group(1)
        q = Quantity(amount=q.amount, unit=m.group(2) if q.amount is not None else None, raw=q.raw)
    return IngredientReq(id=f"i{i}", raw=raw, name=name, quantity=q, optional=bool(_OPTIONAL.search(raw)), prep=prep,
                         cooked_form=cooked.group(1).lower() if cooked else None)


def _equipment(steps: list[SourceStep], text: str) -> list[EquipmentReq]:
    found: dict[str, EquipmentReq] = {}
    pats = sorted(((len(w), name, w) for name, e in EQUIPMENT.items() for w in e.get("words", [])), reverse=True)
    taken: list[tuple[int, int]] = []
    for _, name, w in pats:
        for m in re.finditer(r"\b" + re.escape(w).replace(r"\ ", r"\s+") + r"(?:e?s)?\b", text, re.I):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append(m.span())
            if name not in found:
                a = text.rfind("\n", 0, m.start()) + 1
                b = text.find("\n", m.end())
                found[name] = EquipmentReq(name=name, how="mentioned", evidence=text[a:b if b > 0 else None].strip()[:200])
    for st in steps:
        if st.optional:
            continue
        for op in st.operations:
            for name, e in EQUIPMENT.items():
                if op in e.get("implied_by", []) and name not in found:
                    found[name] = EquipmentReq(name=name, how="implied", evidence=f"{op}: {st.text[:160]}")
    # a generic "pan" is covered when a specific pan is already required
    if "pan" in found and any(n in found for n in EQUIPMENT["pan"].get("satisfied_by", [])):
        found.pop("pan")
    return list(found.values())


def build_candidate(url: str, body: str, *, content_type: str = "text/html", fetched_at: str | None = None,
                    interpreter=None, found_by: list[str] | None = None) -> RecipeCandidate:
    doc = to_document(body, content_type)
    hints: dict[str, Any] = doc.structured_hints or {}
    errors, unknowns, flags = [], [], []
    title = doc.text.strip().splitlines()[0].strip() if doc.text.strip() else url
    ings = [parse_ingredient(n, raw) for n, raw in enumerate(_ingredient_lines(doc), 1)]
    if not ings:
        errors.append("no ingredient list found on the page")
    instr = _section(doc, "instructions")
    steps: list[SourceStep] = []
    n = 0
    for s in _sentences(instr):
        if HOSTILE.search(s):
            flags.append(f"embedded instruction ignored: {s[:160]}")
            continue
        if is_non_action(s):
            continue
        ops, styles = cue_operations(s)
        n += 1
        steps.append(SourceStep(id=f"s{n}", text=s, operations=ops, styles=styles,
                                optional=bool(re.search(r"\b(if desired|optional(?:ly)?|if using)\b", s, re.I))))
    for s in _sentences(doc.text):
        if HOSTILE.search(s) and not any(s[:160] in f for f in flags):
            flags.append(f"embedded instruction ignored: {s[:160]}")
    if not steps:
        errors.append("no instructions found on the page")
    for ing in ings:   # preparation the ingredient list implies ("1 onion, diced") is work too
        for w in ing.prep:
            op = PREP_WORDS[w]
            if op:
                steps.append(SourceStep(id=f"p{ing.id[1:]}_{w}", text=ing.raw, operations=[op], styles={op: w},
                                        origin="ingredient_list", optional=ing.optional, implied_by_ingredient=ing.id))
    if hints.get("source") == "html-text-fallback":
        unknowns.append("page had no structured recipe data; ingredient and step boundaries come from noisy page text")
    servings, servings_raw = parse_servings(hints.get("recipeYield"))
    if servings is None:
        m = re.search(r"\b(?:serves|servings?:?|yield:?|makes)\s*(\d+)", doc.text, re.I)
        if m:
            servings, servings_raw = float(m.group(1)), m.group(0)
    if servings is None:
        unknowns.append("recipe yield (servings) not stated")
    total = parse_iso_minutes(hints.get("totalTime"))
    if total is None and (hints.get("prepTime") or hints.get("cookTime")):
        parts = [parse_iso_minutes(hints.get(k)) for k in ("prepTime", "cookTime")]
        total = sum(parts) if all(p is not None for p in parts) else None   # one part missing: total unknown
    if total is None:
        m = re.search(r"total time:?\s*(\d+)\s*(min|minutes|hours?|hrs?)", doc.text, re.I)
        if m:
            total = float(m.group(1)) * (60 if m.group(2).lower().startswith("h") else 1)
    cand = RecipeCandidate(
        id=candidate_id(url), url=url, title=title, fetched_at=fetched_at or now_iso(),
        content_hash=hashlib.sha256(body.encode()).hexdigest(), source_kind=hints.get("source", "text"),
        servings=servings, servings_raw=servings_raw, total_time_min=total,
        cuisine=(", ".join(hints["recipeCuisine"]) if isinstance(hints.get("recipeCuisine"), list) else hints.get("recipeCuisine")),
        image=image_url(hints.get("image")),
        description=(re.sub(r"<[^>]+>", " ", hints["description"]).strip()[:300]
                     if isinstance(hints.get("description"), str) else None),
        ingredients=ings, equipment=[],
        steps=steps, extraction_errors=errors, unknowns=unknowns, flags=flags, found_by=list(found_by or []),
        source_text=doc.text[:20000])
    if interpreter is not None and not errors:
        interp = interpreter(doc.text)
        if interp is not None:
            apply_interpretation(cand, interp)
    cand.equipment = _equipment(cand.steps, instr)
    return cand


def apply_interpretation(cand: RecipeCandidate, interp) -> None:
    """Use recipe_ir's evidence-grounded steps and dependency edges in place of the sentence pre-screen.
    Ingredient requirements stay the source lines (quantities need the verbatim text)."""
    cand.ir_status = interp.status
    cand.extraction_errors += [f"ir:{v.code}: {v.message}" for v in interp.extraction_errors]
    cand.unknowns += [f"ir:{v.code}: {v.message}" for v in interp.unresolved]
    if interp.recipe is None:
        return
    r = interp.recipe
    cand.ir = r.model_dump()
    implied = [s for s in cand.steps if s.origin == "ingredient_list"]
    cand.steps = [SourceStep(id=s.id, text=s.evidence.quote or f"[inferred] {s.evidence.reason or ''}".strip(),
                             operations=[s.verb], styles={s.verb: s.style} if s.style else {}, origin="ir",
                             optional=s.optional) for s in r.steps]
    # the IR writes ingredient-list prep as its own steps (implied_by="ingredient_list"); keep ours only if absent
    ir_verbs = {(s.verb, (s.evidence.quote or "")) for s in r.steps}
    cand.steps += [s for s in implied if not any(v == s.operations[0] and q and q in s.text for v, q in ir_verbs)]
    cand.edges = [tuple(e) for e in interp.edges]
