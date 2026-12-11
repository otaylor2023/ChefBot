"""Scenario testing: build an explicit SIMULATED kitchen snapshot and/or ASSUMED capability profile, then run the
normal checks on it. Nothing here touches a verdict, a constraint, or a dietary rule; it only produces inputs, and
every input it produces says so (`scenario` on the snapshot / profile, "ASSUMED" notes, ids marked +scenario).

assume(snap, prof, skills=, equipment=, quantities=)   independent switches over the current inputs
generate(kind, seed, base_snap, base_prof, cand, req)  deliberate scenarios built around one target recipe:
    fully_stocked          every recipe ingredient present in at least the scaled amount, every piece of equipment
    one_missing            fully stocked minus one non-staple ingredient            expect inventory=fail
    insufficient_quantity  fully stocked, one measured ingredient at half the need  expect inventory=fail
    missing_equipment      fully stocked minus one piece of equipment               expect equipment=fail
    unsupported_skill      fully stocked; profile supports the recipe's operations except one   expect capability=fail
random(seed, base_snap)                               unrestricted exploration: a seeded random kitchen (no target)

The same (kind, seed, target, base) always yields the same snapshot. The scenario's `expect` names the dimension it
was built to exercise; other dimensions (diet, request, extraction) still decide the label on their own.
"""
from __future__ import annotations
import random as _random
from .checks import EQUIPMENT, _scale, _staple, match_item
from .contracts import (CapabilityProfile, EquipmentItem, InventoryItem, KitchenSnapshot, MealRequest, Operation,
                        Quantity, RecipeCandidate)
from .quantities import fmt

KINDS = ["fully_stocked", "one_missing", "insufficient_quantity", "missing_equipment", "unsupported_skill"]
EXPECT = {"fully_stocked": {"inventory": "pass", "equipment": "pass"},
          "one_missing": {"inventory": "fail"}, "insufficient_quantity": {"inventory": "fail"},
          "missing_equipment": {"equipment": "fail"}, "unsupported_skill": {"capability": "fail"}}
RANDOM_POOL = ["egg", "spinach", "onion", "garlic", "chicken breast", "rice", "chickpeas", "tomato", "coconut milk",
               "tamari", "soy sauce", "butter", "milk", "cheddar cheese", "parmesan", "spaghetti", "rice noodles",
               "bell pepper", "carrot", "potato", "lentils", "tofu", "ground beef", "shrimp", "lemon", "ginger",
               "scallion", "black beans", "corn tortillas", "flour", "sugar", "broccoli", "mushrooms", "salmon",
               "yogurt", "basil", "cilantro", "zucchini", "miso", "kombu"]


def _mark(snap: KitchenSnapshot, kind: str, seed, assumptions: list[str], expect=None, target=None,
          base: KitchenSnapshot | None = None) -> KitchenSnapshot:
    base_ref = (base or snap).ref()
    prev = (base or snap).scenario or {}
    scen = {"kind": kind, "seed": seed, "base": prev.get("base", base_ref),
            "assumptions": list(prev.get("assumptions", [])) + assumptions,
            "expect": expect or prev.get("expect") or {}, "target": target or prev.get("target")}
    sid = snap.id.split("+scenario")[0] + f"+scenario:{kind}" + (f":{seed}" if seed is not None else "")
    return snap.model_copy(update={"id": sid, "scenario": scen,
                                   "notes": list(snap.notes) + [f"SIMULATED by scenario testing: {', '.join(assumptions)}"]})


def assume(snap: KitchenSnapshot, prof: CapabilityProfile, *, skills=False, equipment=False, quantities=False
           ) -> tuple[KitchenSnapshot, CapabilityProfile]:
    """Each switch changes inputs only. Missing ingredients stay missing; diet facts and requests are untouched."""
    a_snap: list[str] = []
    if equipment:
        have = {e.name.lower() for e in snap.equipment}
        eq = [e.model_copy(update={"available": True, "note": "ASSUMED available (scenario)"}) if not e.available else e
              for e in snap.equipment]
        eq += [EquipmentItem(id=f"assumed-{n.replace(' ', '-')}", name=n, note="ASSUMED present (scenario)")
               for n in EQUIPMENT if n not in have]
        snap = snap.model_copy(update={"equipment": eq, "equipment_complete": True})
        a_snap.append("all equipment available")
    if quantities:
        snap = snap.model_copy(update={"ingredients": [i.model_copy(update={"quantity_assumption": "sufficient"})
                                                       for i in snap.ingredients]})
        a_snap.append("every listed ingredient in sufficient quantity (missing ones stay missing)")
    if a_snap:
        snap = _mark(snap, "assume", None, a_snap)
    if skills:
        prof = assume_all_skills(prof)
    return snap, prof


def assume_all_skills(prof: CapabilityProfile, except_ops: list[str] | None = None) -> CapabilityProfile:
    except_ops = except_ops or []
    ops = {k: Operation(status="supported", note="ASSUMED (scenario)", evidence="scenario assumption, not a test")
           for k in prof.operations}
    for op in except_ops:
        ops[op] = Operation(status="unsupported", note="set unsupported by the scenario", evidence="scenario")
    what = "all cooking skills available" + (f" except {', '.join(except_ops)}" if except_ops else "")
    return prof.model_copy(update={
        "name": f"{prof.name.split('+')[0]}+ASSUMED-skills" + (f"-minus-{'-'.join(except_ops)}" if except_ops else ""),
        "environment": "simulation", "operations": ops, "default_status": "supported",
        "evidence": [f"SCENARIO: {what}; derived from {prof.name} ({prof.environment}). Says nothing about real hardware."],
        "scenario": {"kind": "assume_skills", "base": f"{prof.name} v{prof.version} ({prof.environment})",
                     "assumptions": [what + " (assumed, not a hardware claim)"], "except": except_ops}})


def _stocked_items(cand: RecipeCandidate, req: MealRequest, snap: KitchenSnapshot) -> list[InventoryItem]:
    scale, _ = _scale(req, cand)
    items = []
    for n, i in enumerate(cand.ingredients):
        if i.optional or _staple(snap, i.name):
            continue
        q = None
        if i.quantity.amount is not None and scale:
            amt = i.quantity.amount * scale * 1.5            # comfortably more than the scaled need
            q = Quantity(amount=amt, unit=i.quantity.unit, raw=fmt(amt, i.quantity.unit))
        # label facts are never invented: copy only those the user supplied for the same item in the base kitchen
        src = match_item(snap, i.raw, i.name)
        facts = dict(src.facts) if src is not None else {}
        items.append(InventoryItem(id=f"s{n}", name=i.name, quantity=q, state=i.cooked_form, facts=facts,
                                   composition=src.composition if src is not None else None,
                                   evidence="SIMULATED amount (scenario)" + (
                                       f"; label facts copied from base item '{src.name}' ({src.evidence})"
                                       if src is not None and (src.facts or src.composition) else "")))
    return items


def generate(kind: str, seed: int, base_snap: KitchenSnapshot, base_prof: CapabilityProfile, cand: RecipeCandidate,
             req: MealRequest) -> tuple[KitchenSnapshot, CapabilityProfile, str]:
    """-> (simulated snapshot, profile, one-line description). Raises ValueError when the kind does not apply."""
    if kind not in KINDS:
        raise ValueError(f"unknown scenario kind {kind!r}")
    rng = _random.Random(f"{kind}:{seed}:{cand.id}")
    items = _stocked_items(cand, req, base_snap)
    eq = [EquipmentItem(id=f"e{n}", name=e.name, note="SIMULATED (scenario)") for n, e in enumerate(cand.equipment)]
    prof = base_prof
    detail = ""
    if kind == "one_missing":
        if not items:
            raise ValueError("every required ingredient is a staple or optional; nothing to remove")
        gone = rng.choice(items)
        items = [i for i in items if i is not gone]
        detail = f"'{gone.name}' removed"
    elif kind == "insufficient_quantity":
        measured = [i for i in items if i.quantity is not None and i.quantity.amount]
        if not measured:
            raise ValueError("no ingredient with a measured amount to shorten")
        short = rng.choice(measured)
        amt = short.quantity.amount / 1.5 * 0.5                  # half of the scaled need
        items = [i if i is not short else i.model_copy(update={"quantity": Quantity(
            amount=amt, unit=short.quantity.unit, raw=fmt(amt, short.quantity.unit))}) for i in items]
        detail = f"'{short.name}' at half the amount needed for {req.servings or cand.servings or '?'} servings"
    elif kind == "missing_equipment":
        if not eq:
            raise ValueError("the recipe names or implies no equipment")
        gone = rng.choice(eq)
        eq = [e for e in eq if e is not gone]
        detail = f"'{gone.name}' removed"
    elif kind == "unsupported_skill":
        ops = sorted({op for s in cand.steps if not s.optional for op in s.operations})
        if not ops:
            raise ValueError("no recognised operation in the recipe's steps")
        op = rng.choice(ops)
        prof = assume_all_skills(base_prof, except_ops=[op])
        detail = f"operation '{op}' unsupported; the recipe's other operations ASSUMED supported"
    snap = KitchenSnapshot(id=base_snap.id.split("+scenario")[0], version=1, captured_at=base_snap.captured_at,
                           capability_profile=prof.name, ingredients=items, equipment=eq, staples=list(base_snap.staples),
                           inventory_complete=True, equipment_complete=True,
                           notes=[f"SIMULATED kitchen for scenario '{kind}' (seed {seed}) around '{cand.title}'"])
    what = {"fully_stocked": "kitchen stocked for the target recipe", "one_missing": "stocked, one ingredient missing",
            "insufficient_quantity": "stocked, one ingredient short", "missing_equipment": "stocked, one tool missing",
            "unsupported_skill": "stocked, one skill unsupported"}[kind]
    assumptions = [f"{what}" + (f": {detail}" if detail else "")]
    snap = _mark(snap, kind, seed, assumptions, expect=EXPECT[kind], target={"id": cand.id, "title": cand.title},
                 base=snap)
    snap.scenario["base"] = base_snap.ref()
    return snap, prof, assumptions[0]


def random_kitchen(seed: int, base_snap: KitchenSnapshot) -> KitchenSnapshot:
    """Unrestricted exploration: a seeded random kitchen (no target recipe, no expectation)."""
    rng = _random.Random(f"random:{seed}")
    names = rng.sample(RANDOM_POOL, rng.randint(6, 18))
    units = [("g", 100, 1000), (None, 1, 8), ("ml", 100, 1000)]
    items = []
    for n, name in enumerate(names):
        u, lo, hi = rng.choice(units)
        amt = rng.randint(lo, hi)
        items.append(InventoryItem(id=f"r{n}", name=name, quantity=Quantity(amount=amt, unit=u, raw=fmt(amt, u)),
                                   evidence="SIMULATED (random scenario)"))
    eq = [EquipmentItem(id=f"e{n}", name=e, note="SIMULATED (random scenario)")
          for n, e in enumerate(rng.sample(list(EQUIPMENT), rng.randint(3, len(EQUIPMENT))))]
    snap = KitchenSnapshot(id=base_snap.id.split("+scenario")[0], version=1, captured_at=base_snap.captured_at,
                           capability_profile=base_snap.capability_profile, ingredients=items, equipment=eq,
                           staples=list(base_snap.staples), notes=[f"SIMULATED random kitchen (seed {seed})"])
    snap = _mark(snap, "random", seed, [f"random kitchen, seed {seed}: {len(items)} ingredients, {len(eq)} tools"],
                 expect={}, base=snap)
    snap.scenario["base"] = base_snap.ref()
    return snap


def check_expectation(snap: KitchenSnapshot, rec: dict | None) -> dict | None:
    """Did the target recipe's dimensions come out as the scenario was built to produce? (A sanity check of the
    scenario and the checker together; it never changes the result.)"""
    sc = snap.scenario or {}
    if not sc.get("expect") or not sc.get("target"):
        return None
    if rec is None:
        return {"ok": False, "detail": "target recipe not in the results"}
    got = {d: rec["dimensions"].get(d) for d in sc["expect"]}
    return {"ok": got == sc["expect"], "expected": sc["expect"], "got": got, "label": rec["label"]}
