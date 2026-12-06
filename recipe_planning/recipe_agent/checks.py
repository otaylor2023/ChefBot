"""Deterministic feasibility checks: one RecipeCandidate x MealRequest x KitchenSnapshot x CapabilityProfile ->
Recommendation with a pass/fail/unknown verdict per dimension, every ConstraintResult with its evidence, all
blockers (never just the first), and the label derived from them.

Order of authority: hard constraints decide eligibility; preferences only rank among candidates with the same
label. Nothing here calls a model.
"""
from __future__ import annotations
import re
from pathlib import Path
import yaml
from recipe_ir.choose import canon, have, _singular
from .contracts import (Blocker, CapabilityProfile, ConstraintResult, EvidenceRef, InventoryItem, KitchenSnapshot,
                        MealRequest, Recommendation, RecipeCandidate)
from .quantities import compare, fmt, is_vague

HERE = Path(__file__).resolve().parent
DIET = yaml.safe_load((HERE / "rules" / "diet_rules.yaml").read_text())
EQUIPMENT = yaml.safe_load((HERE / "rules" / "equipment.yaml").read_text())["equipment"]
HARD_REQUEST_KINDS = {"diet", "exclude_ingredient", "require_ingredient", "max_time", "avoid_equipment"}


def _word_re(term: str) -> re.Pattern:
    return re.compile(r"(?<![\w-])" + re.escape(term).replace(r"\ ", r"[\s-]+") + r"(?![\w-])", re.I)


# ------------------------------------------------------------------ kitchen matching
def match_item(snapshot: KitchenSnapshot, raw: str, name: str) -> InventoryItem | None:
    """The kitchen item that covers a recipe ingredient. A diet-qualified ingredient ("gluten-free spaghetti") is
    covered only by an item whose label facts confirm the qualifier."""
    by_name = {i.name: i for i in snapshot.ingredients}
    hit = have(list(by_name), name)
    if hit is None:
        return None
    item = by_name[hit]
    low = raw.lower()
    for rule in DIET["rules"].values():
        if any(_word_re(q).search(low) for q in rule.get("qualifiers", [])):
            if item.facts.get(rule["fact"]) is not True:
                return None
    return item


def _staple(snapshot: KitchenSnapshot, name: str) -> str | None:
    return have(snapshot.staples, name) if snapshot.staples else None


def _eq_canonical(name: str) -> str | None:
    low = name.lower()
    best = None
    for canon_name, e in EQUIPMENT.items():         # the head noun wins: "pot lid" is a lid, "frying pan" a skillet
        for w in [canon_name] + e.get("words", []):
            m = None
            for m in _word_re(w).finditer(low):
                pass
            if m is not None and (best is None or (m.end(), len(w)) > best[1]):
                best = (canon_name, (m.end(), len(w)))
    return best[0] if best else None


# ------------------------------------------------------------------ dietary
def _known_terms() -> list[str]:
    terms = {t.lower() for group in DIET.get("known_foods", {}).values() for t in group}
    # ingredient names are stored singular ("chickpea", "black bean"): recognize the singular of each term too
    terms |= {re.sub(r"(?:es|s)$", "", t) if t.endswith(("oes", "ches", "shes")) else re.sub(r"s$", "", t)
              for t in terms if t.endswith("s") and not t.endswith("ss")}
    return sorted(terms, key=len, reverse=True)


KNOWN_FOODS = _known_terms()


def _recognized(name: str, rule: dict) -> str | None:
    """The reviewed term that identifies this ingredient (its head noun: the term matching furthest right), or None.
    Only plain single foods whose diet status the incompatible/unknown_if lists fully capture are on the list."""
    low = name.lower().replace("-", " ")
    best, end = None, -1
    for t in list(rule.get("compatible", [])) + KNOWN_FOODS:
        for m in _word_re(t.replace("-", " ")).finditer(low):
            if m.end() > end or (m.end() == end and len(t) > len(best or "")):
                best, end = t, m.end()
    return best


def diet_verdict(rule_id: str, raw: str, item: InventoryItem | None, name: str | None = None) -> tuple[str, str, list[EvidenceRef]]:
    rule = DIET["rules"][rule_id]
    ev = [EvidenceRef(kind="ingredient_line", text=raw)]
    rv = f"diet_rules {DIET['version']}:{rule_id}"
    if item is not None:
        fact = item.facts.get(rule["fact"])
        if fact is True:
            return "pass", f"kitchen product '{item.name}' is labeled {rule['label']}", ev + [
                EvidenceRef(kind="kitchen", text=f"{item.name}: {rule['fact']}=true", where=item.evidence)]
        if fact is False:
            return "fail", f"kitchen product '{item.name}' is labeled not {rule['label']}", ev + [
                EvidenceRef(kind="kitchen", text=f"{item.name}: {rule['fact']}=false", where=item.evidence)]
        if item.composition is not None:
            verdicts = [diet_verdict(rule_id, part, None, part) for part in item.composition]
            kv = EvidenceRef(kind="kitchen", text=f"{item.name} label: {', '.join(item.composition)}", where=item.evidence)
            if any(v[0] == "fail" for v in verdicts):
                bad = [p for p, v in zip(item.composition, verdicts) if v[0] == "fail"]
                return "fail", f"'{item.name}' label lists {', '.join(bad)}", ev + [kv]
            if any(v[0] == "unknown" for v in verdicts):
                unk = [p for p, v in zip(item.composition, verdicts) if v[0] == "unknown"]
                return "unknown", f"'{item.name}' label lists {', '.join(unk)} (composition varies)", ev + [kv]
            return "pass", f"every component on the '{item.name}' label passes the {rule['label']} rules", ev + [kv]
    low = raw.lower()
    for q in rule.get("qualifiers", []):
        if _word_re(q).search(low):
            return "pass", f"the recipe asks for a '{q}' product (must be used as labeled)", ev + [
                EvidenceRef(kind="rule", text=f"qualifier '{q}'", where=rv)]
    masked = low
    for c in sorted(rule.get("compatible", []), key=len, reverse=True):
        masked = _word_re(c).sub(" ", masked)
    for t in sorted(rule["incompatible"], key=len, reverse=True):
        if _word_re(t).search(masked):
            return "fail", f"'{t}' conflicts with {rule['label']}", ev + [EvidenceRef(kind="rule", text=f"incompatible: {t}", where=rv)]
    for t in sorted(rule["unknown_if"], key=len, reverse=True):
        if _word_re(t).search(masked):
            return "unknown", f"'{t}' composition varies by product; no label facts supplied", ev + [
                EvidenceRef(kind="rule", text=f"unknown_if: {t}", where=rv)]
    # closed world: pass only an ingredient the reviewed lists recognize; anything else is unknown, never a silent pass
    known = _recognized(name if name is not None else raw, rule)
    if known is None:
        return "unknown", (f"'{name or raw}' is not in the reviewed food list, so its {rule['label']} status cannot be "
                           f"verified (no label facts supplied)"), ev + [
            EvidenceRef(kind="rule", text="unrecognized ingredient", where=rv)]
    return "pass", f"'{known}' is a reviewed food with nothing listed against {rule['label']}", ev + [
        EvidenceRef(kind="rule", text=f"known food: {known}", where=rv)]


def _aggregate(verdicts: list[str]) -> str:
    if "fail" in verdicts:
        return "fail"
    if "unknown" in verdicts:
        return "unknown"
    return "pass"


# ------------------------------------------------------------------ evaluation
def _scale(req: MealRequest, cand: RecipeCandidate) -> tuple[float | None, str]:
    if req.servings is None:
        return 1.0, "servings not requested: recipe amounts unscaled"
    if cand.servings is None:
        return None, f"recipe yield unknown; cannot scale to {req.servings} servings"
    return req.servings / cand.servings, f"scaled x{req.servings / cand.servings:g} ({cand.servings:g} -> {req.servings} servings)"


def evaluate(cand: RecipeCandidate, req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile,
             omit: set[str] | None = None) -> Recommendation:
    omit = omit or set()
    cid = cand.id
    R: list[ConstraintResult] = []

    def add(constraint_id, dim, verdict, explanation, subject=None, evidence=None, missing=None):
        R.append(ConstraintResult(candidate_id=cid, constraint_id=constraint_id, dimension=dim, verdict=verdict,
                                  subject=subject, evidence=evidence or [], missing=missing, explanation=explanation))

    ings = [i for i in cand.ingredients if i.id not in omit]
    items = {i.id: match_item(snap, i.raw, i.name) for i in ings}
    # extraction
    for n, e in enumerate(cand.extraction_errors, 1):
        add(f"extract:{n}", "extraction", "unknown", e, evidence=[EvidenceRef(kind="page", text=e, where=cand.url)])
    if cand.ir_status == "recipe_findings" and cand.ir:
        add("extract:recipe_gap", "extraction", "unknown", "recipe_ir reports a gap in the recipe itself (see unknowns)",
            evidence=[EvidenceRef(kind="page", text=u, where=cand.url) for u in cand.unknowns if u.startswith("ir:")][:3])
    # hard request constraints (soft ones are preference fit below)
    for c in req.constraints:
        if c.kind == "diet":
            if c.value not in DIET["rules"]:
                add(c.id, "dietary" if c.force == "hard" else "preference", "unknown",
                    f"'{c.value}' is not in the modeled dietary rules; cannot verify", subject=c.value,
                    evidence=[EvidenceRef(kind="request", text=c.source_text)])
                continue
            per = []
            for i in ings:
                v, why, ev = diet_verdict(c.value, i.raw, items[i.id], i.name)
                per.append((i, v, why, ev))
            for i, v, why, ev in per:
                if v != "pass":
                    add(c.id, "dietary" if c.force == "hard" else "preference", v, why, subject=i.raw,
                        evidence=ev + [EvidenceRef(kind="request", text=c.source_text)])
            if all(v == "pass" for _, v, _, _ in per):
                add(c.id, "dietary" if c.force == "hard" else "preference", "pass" if ings else "unknown",
                    f"all {len(ings)} ingredient lines pass the modeled {DIET['rules'][c.value]['label']} rules"
                    if ings else "no ingredients to check",
                    evidence=[EvidenceRef(kind="rule", text=f"diet_rules {DIET['version']}:{c.value}"),
                              EvidenceRef(kind="request", text=c.source_text)])
        elif c.kind == "exclude_ingredient":
            rx = re.compile(r"\b" + re.escape(_singular(c.value.lower())) + r"(?:e?s)?\b", re.I)
            hits = [i for i in ings if rx.search(i.raw)]
            dim = "request" if c.force == "hard" else "preference"
            for i in hits:
                add(c.id, dim, "fail", f"contains excluded '{c.value}'", subject=i.raw,
                    evidence=[EvidenceRef(kind="ingredient_line", text=i.raw), EvidenceRef(kind="request", text=c.source_text)])
            if not hits:
                add(c.id, dim, "pass" if ings else "unknown", f"no ingredient line mentions '{c.value}'",
                    evidence=[EvidenceRef(kind="request", text=c.source_text)])
        elif c.kind == "require_ingredient":
            rx = re.compile(r"\b" + re.escape(_singular(c.value.lower())) + r"(?:e?s)?\b", re.I)
            hits = [i for i in ings if rx.search(i.raw) and not i.optional]
            dim = "request" if c.force == "hard" else "preference"
            add(c.id, dim, "pass" if hits else "fail",
                f"includes {c.value}: {hits[0].raw}" if hits else f"no required (non-optional) ingredient is {c.value}",
                subject=c.value, evidence=[EvidenceRef(kind="ingredient_line", text=h.raw) for h in hits[:2]]
                + [EvidenceRef(kind="request", text=c.source_text)])
        elif c.kind == "max_time":
            dim = "request" if c.force == "hard" else "preference"
            lim = float(c.value)
            if cand.total_time_min is None:
                add(c.id, dim, "unknown", f"total time not stated (limit {lim:g} min)", subject="time")
            else:
                add(c.id, dim, "pass" if cand.total_time_min <= lim else "fail",
                    f"total time {cand.total_time_min:g} min vs limit {lim:g} min", subject="time",
                    evidence=[EvidenceRef(kind="page", text=f"total time {cand.total_time_min:g} min", where=cand.url)])
        elif c.kind in ("cuisine", "dish", "protein") and c.force == "hard":
            val = re.sub(r"[-_]+", " ", c.value.lower())
            title = re.sub(r"[-_]+", " ", cand.title.lower())
            if c.kind == "protein":
                rx = re.compile(r"\b" + re.escape(_singular(val)) + r"(?:e?s)?\b", re.I)
                v = "pass" if any(rx.search(i.raw) and not i.optional for i in ings) else "fail"
                why = f"protein {c.value}: " + ("in the ingredient list" if v == "pass" else "not a required ingredient")
            elif c.kind == "dish":
                v = "pass" if re.search(r"\b" + re.escape(val) + r"\b", title) else "unknown"
                why = f"dish '{c.value}': " + ("named in the title" if v == "pass" else "the title does not name it")
            else:
                stated = (cand.cuisine or "").lower()
                v = "pass" if re.search(r"\b" + re.escape(val) + r"\b", title + " " + stated) else ("fail" if stated else "unknown")
                why = f"cuisine '{c.value}': page states '{cand.cuisine}'" if stated else f"cuisine '{c.value}': not stated on the page"
            add(c.id, "request", v, why, subject=c.kind, evidence=[EvidenceRef(kind="request", text=c.source_text)])
        elif c.kind == "avoid_equipment":
            need = [e for e in cand.equipment if e.name == c.value]
            dim = "request" if c.force == "hard" else "preference"
            add(c.id, dim, "fail" if need else "pass",
                f"needs the {c.value}: {need[0].evidence}" if need else f"no step needs the {c.value}", subject=c.value,
                evidence=[EvidenceRef(kind="instruction", text=need[0].evidence)] if need else [])
    # inventory
    scale, scale_note = _scale(req, cand)
    for i in ings:
        if i.optional:
            continue
        cons = f"kitchen:{i.id}"
        ev = [EvidenceRef(kind="ingredient_line", text=i.raw, where=cand.url)]
        st = _staple(snap, i.name)
        if st:
            add(cons, "inventory", "pass", f"'{st}' is a declared staple", subject=i.name,
                evidence=ev + [EvidenceRef(kind="kitchen", text=f"staple: {st}", where=snap.ref())])
            continue
        item = items[i.id]
        if item is None:
            amount = fmt(i.quantity.amount * scale, i.quantity.unit) if (i.quantity.amount is not None and scale) else None
            if snap.inventory_complete:
                add(cons, "inventory", "fail", f"not in the kitchen: {i.raw}", subject=i.name, evidence=ev,
                    missing=i.raw + (f" (x{scale:g} for {req.servings} servings: {amount})" if scale not in (None, 1.0) and amount else ""))
            else:
                add(cons, "inventory", "unknown", f"not listed in a partial snapshot: {i.name}", subject=i.name, evidence=ev)
            continue
        kev = ev + [EvidenceRef(kind="kitchen", text=f"{item.name}: {item.quantity.raw if item.quantity else 'amount unknown'}"
                                + (f", {item.state}" if item.state else ""), where=snap.ref())]
        if not item.available or item.accessible is False:
            why = "not available" if not item.available else f"not accessible ({item.location or 'location'})"
            add(cons, "inventory", "fail", f"'{item.name}' is listed but {why}", subject=i.name, evidence=kev,
                missing=i.name)
            continue
        if i.cooked_form:
            if item.state is None:
                add(cons, "inventory", "unknown", f"recipe needs {i.cooked_form} {i.name}; kitchen state of '{item.name}' unknown",
                    subject=i.name, evidence=kev)
                continue
            if item.state.lower() not in (i.cooked_form, "cooked"):
                add(cons, "inventory", "fail", f"recipe needs {i.cooked_form} {i.name}; kitchen has it {item.state} "
                    "(cooking it first is a step this recipe does not include)", subject=i.name, evidence=kev,
                    missing=f"{i.cooked_form} {i.name}")
                continue
        if item.quantity_assumption == "sufficient":
            add(cons, "inventory", "pass", f"{item.name}: quantity ASSUMED sufficient by the test scenario (not measured)",
                subject=i.name, evidence=kev + [EvidenceRef(kind="kitchen", text="scenario assumption: sufficient quantity",
                                                            where=snap.ref())])
            continue
        if i.quantity.amount is None and is_vague(i.raw):
            add(cons, "inventory", "pass", f"'{i.raw}': unmeasured amount; presence of '{item.name}' checked",
                subject=i.name, evidence=kev)
            continue
        verdict, why = compare(i.quantity, item.quantity, scale, item.name)
        add(cons, "inventory", verdict, f"{item.name}: {why}" + (f" [{scale_note}]" if scale not in (None, 1.0) else ""),
            subject=i.name, evidence=kev,
            missing=f"{why.split('(short ')[-1].rstrip(')')} more {i.name}" if verdict == "fail" else None)
    # equipment
    kitchen_eq: dict[str, list] = {}
    for e in snap.equipment:
        c = _eq_canonical(e.name)
        if c:
            kitchen_eq.setdefault(c, []).append(e)
    for req_eq in cand.equipment:
        cons = f"kitchen:equipment:{req_eq.name}"
        options = [req_eq.name] + EQUIPMENT.get(req_eq.name, {}).get("satisfied_by", [])
        present = [e for o in options for e in kitchen_eq.get(o, [])]
        ev = [EvidenceRef(kind="instruction", text=req_eq.evidence, where=cand.url)]
        if any(e.available for e in present):
            e = next(e for e in present if e.available)
            add(cons, "equipment", "pass", f"{req_eq.name}: kitchen has '{e.name}'", subject=req_eq.name,
                evidence=ev + [EvidenceRef(kind="kitchen", text=e.name, where=snap.ref())])
        elif present:
            e = present[0]
            add(cons, "equipment", "fail", f"{req_eq.name}: '{e.name}' is unavailable" + (f" ({e.note})" if e.note else ""),
                subject=req_eq.name, evidence=ev + [EvidenceRef(kind="kitchen", text=f"{e.name}: unavailable", where=snap.ref())],
                missing=req_eq.name)
        elif snap.equipment_complete:
            add(cons, "equipment", "fail", f"{req_eq.name} ({req_eq.how}) is not in the kitchen", subject=req_eq.name,
                evidence=ev, missing=req_eq.name)
        else:
            add(cons, "equipment", "unknown", f"{req_eq.name} not listed in a partial snapshot", subject=req_eq.name, evidence=ev)
    # capability
    for st in cand.steps:
        if st.optional or (st.implied_by_ingredient and st.implied_by_ingredient in omit):
            continue
        if st.implied_by_ingredient:
            item = items.get(st.implied_by_ingredient)
            style = st.styles.get(st.operations[0]) if st.operations else None
            if item is not None and item.state and style and item.state.lower() == style:
                continue              # the kitchen already has it in that state
        cons = f"profile:{prof.name}:{st.id}"
        ev = [EvidenceRef(kind="instruction" if st.origin != "ingredient_list" else "ingredient_line", text=st.text, where=cand.url)]
        if not st.operations:
            if prof.environment == "human":
                add(cons, "capability", "pass", "a person reads and performs this step (no operation recognised)",
                    subject=st.text[:80], evidence=ev)
            else:
                add(cons, "capability", "unknown", "no recognised operation in this step; cannot match it to the profile",
                    subject=st.text[:80], evidence=ev)
            continue
        verdicts, notes = [], []
        for op in st.operations:
            key, o = prof.lookup(op, st.styles.get(op))
            v = {"supported": "pass", "partial": "unknown", "unsupported": "fail", "unknown": "unknown"}[o.status]
            verdicts.append(v)
            notes.append(f"{key}: {o.status}" + (f" ({o.note})" if o.note else ""))
        v = _aggregate(verdicts)
        add(cons, "capability", v, "; ".join(notes), subject=st.text[:80],
            evidence=ev + [EvidenceRef(kind="profile", text="; ".join(notes), where=f"{prof.name} v{prof.version}")],
            missing=st.text[:120] if v == "fail" else None)
    pref = _preference(cand, req, ings, items, R)
    return _finish(cand, req, snap, prof, R, pref, omit)


def _preference(cand, req, ings, items, R) -> dict:
    matched, missed, unknown = [], [], []
    for c in req.soft():
        def norm(x: str) -> str:
            return re.sub(r"[-_]+", " ", x.lower())
        title, val = norm(cand.title), norm(c.value)
        if c.kind == "dish":
            (matched if re.search(r"\b" + re.escape(val) + r"\b", title) else missed).append(f"dish: {c.value}")
        elif c.kind == "cuisine":
            (matched if re.search(r"\b" + re.escape(val) + r"\b", title + " " + (cand.cuisine or "").lower()) else
             (unknown if not cand.cuisine else missed)).append(f"cuisine: {c.value}")
        elif c.kind == "protein":
            rx = re.compile(r"\b" + re.escape(_singular(c.value)) + r"(?:e?s)?\b", re.I)
            (matched if any(rx.search(i.raw) for i in ings) else missed).append(f"protein: {c.value}")
        else:   # soft diet / exclude / time / equipment: read the results computed above
            vs = [r.verdict for r in R if r.constraint_id == c.id]
            v = _aggregate(vs) if vs else "unknown"
            {"pass": matched, "fail": missed, "unknown": unknown}[v].append(f"{c.kind}: {c.value}")
    used = sum(1 for i in ings if items.get(i.id) is not None)
    use = round(used / len(ings), 3) if ings else 0.0
    return {"score": round(len(matched) - len(missed) + 0.5 * use, 3), "matched": matched, "missed": missed,
            "unknown": unknown, "kitchen_use": use}


def _change_needed(r: ConstraintResult, req: MealRequest, prof: CapabilityProfile) -> str:
    if r.dimension == "dietary":
        if r.verdict == "fail":
            return f"choose another recipe, or a reviewed substitution for '{r.subject}' (a new variant, rechecked)"
        return f"confirm the composition of '{r.subject}' (e.g. a product label fact in the kitchen snapshot)"
    if r.dimension == "inventory":
        return f"get {r.missing}" if r.verdict == "fail" and r.missing else f"state the kitchen amount/state for '{r.subject}'"
    if r.dimension == "equipment":
        return f"a working {r.subject}" if r.verdict == "fail" else f"confirm whether the kitchen has a {r.subject}"
    if r.dimension == "capability":
        if r.verdict == "fail":
            return f"a person or another capability for: {r.subject}"
        return f"review whether {prof.name} can do this step: {r.subject}"
    if r.dimension == "request":
        c = next((c for c in req.constraints if c.id == r.constraint_id), None)
        if r.verdict == "unknown":
            return f"the recipe's {r.subject or 'missing fact'}"
        return f"another recipe (hard constraint: {c.kind} {c.value})" if c else "another recipe"
    if r.dimension == "extraction":
        return "a page with a readable recipe, or a re-extraction"
    return "review"


def _finish(cand, req, snap, prof, R, pref, omit) -> Recommendation:
    dims: dict[str, str] = {}
    for d in ("request", "dietary", "inventory", "equipment", "capability", "extraction"):
        vs = [r.verdict for r in R if r.dimension == d]
        dims[d] = _aggregate(vs) if vs else ("pass" if d != "extraction" else "pass")
    blockers = [Blocker(dimension=r.dimension, verdict=r.verdict, constraint_id=r.constraint_id, subject=r.subject,
                        explanation=r.explanation, change_needed=_change_needed(r, req, prof))
                for r in R if r.verdict != "pass" and r.dimension != "preference"]
    if dims["dietary"] == "fail" or dims["request"] == "fail":
        label = "excluded"
    elif dims["dietary"] == "unknown" or dims["request"] == "unknown" or dims["extraction"] == "unknown":
        label = "needs_clarification"
    elif dims["capability"] == "fail" or dims["equipment"] == "fail":
        label = "needs_assistance"
    elif dims["inventory"] == "fail":
        label = "missing_ingredients"
    elif "unknown" in dims.values():
        label = "needs_clarification"
    else:
        label = "eligible"
    names = {i.id: i.raw for i in cand.ingredients}
    variant = cand.id + (f"#omit:{','.join(sorted(omit))}" if omit else "")
    return Recommendation(candidate_id=cand.id, variant_id=variant,
                          variant_changes=[f"omit optional '{names[i]}'" for i in sorted(omit)], title=cand.title,
                          url=cand.url, label=label, dimensions=dims, blockers=blockers, preference=pref, results=R,
                          snapshot=snap.ref(), profile=f"{prof.name} v{prof.version}")


LABEL_ORDER = ["eligible", "missing_ingredients", "needs_assistance", "needs_clarification", "excluded"]


def evaluate_with_variants(cand, req, snap, prof) -> Recommendation:
    """Evaluate as written; if blockers sit only on OPTIONAL ingredients (diet, exclusion, or absent from the
    kitchen), evaluate the explicit variant that omits them and keep whichever label is better. The variant's
    changes are listed; nothing is dropped silently."""
    full = evaluate(cand, req, snap, prof)
    opt = {i.id for i in cand.ingredients if i.optional}
    if not opt:
        return full
    raws = {i.raw: i.id for i in cand.ingredients}
    bad_opt = {raws[r.subject] for r in full.results
               if r.verdict != "pass" and r.subject in raws and raws[r.subject] in opt}
    missing_opt = {i.id for i in cand.ingredients if i.optional and match_item(snap, i.raw, i.name) is None
                   and not _staple(snap, i.name)}
    omit = bad_opt | missing_opt
    if not omit:
        return full
    var = evaluate(cand, req, snap, prof, omit=omit)
    return var if LABEL_ORDER.index(var.label) <= LABEL_ORDER.index(full.label) else full
