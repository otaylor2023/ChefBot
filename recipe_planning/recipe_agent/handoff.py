"""Selection -> PlanningHandoff. Rechecks the selected candidate against the LATEST supplied kitchen snapshot and
profile; stale or changed facts can only block, never silently pass. Steps keep their source wording; ordering
comes from recipe_ir's dependency edges when the IR was extracted, else the source order (stated as an
assumption). Cycles invalidate the export. Unsupported steps stay in the plan and block the eligible label.
When the IR exists, recipe_ir.to_job.compile_job builds the ChefBot job with include_unsupported=True.
No executable robot calls are produced.
"""
from __future__ import annotations
from typing import Any
from .checks import evaluate
from .contracts import (Blocker, CapabilityProfile, HandoffStep, KitchenSnapshot, MealRequest, PlanningHandoff, RecipeCandidate,
                        Recommendation)


def find_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Kahn's algorithm; returns the nodes left in a cycle (empty when acyclic)."""
    indeg = {n: 0 for n in nodes}
    out: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in edges:
        if a in indeg and b in indeg:
            out[a].append(b)
            indeg[b] += 1
    queue = [n for n, d in indeg.items() if d == 0]
    seen = 0
    while queue:
        n = queue.pop()
        seen += 1
        for m in out[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    return [n for n, d in indeg.items() if d > 0] if seen < len(nodes) else []


def _omit_from_variant(variant_id: str) -> set[str]:
    return set(variant_id.split("#omit:", 1)[1].split(",")) if "#omit:" in variant_id else set()


def build_handoff(run_id: str, cand: RecipeCandidate, original: Recommendation | None, req: MealRequest,
                  latest: KitchenSnapshot, prof: CapabilityProfile, *, run_snapshot_ref: str | None = None,
                  variant_id: str | None = None, run_snapshot_fp: str | None = None,
                  run_profile_fp: str | None = None) -> PlanningHandoff:
    """Always re-evaluates against `latest` and `prof` (the inputs in force at selection). The label from the search
    is kept only for comparison; the handoff's eligibility comes from this recheck. run_snapshot_fp/run_profile_fp
    (content hashes of the inputs the search used) detect edits that keep the same id@version or profile name."""
    omit = _omit_from_variant(variant_id or (original.variant_id if original else cand.id))
    rec = evaluate(cand, req, latest, prof, omit=omit)             # recheck against the latest facts
    ref_changed = run_snapshot_ref is not None and run_snapshot_ref != latest.ref()
    content_changed = run_snapshot_fp is not None and run_snapshot_fp != latest.fingerprint()
    stale = ref_changed or content_changed
    profile_changed = run_profile_fp is not None and run_profile_fp != prof.fingerprint()
    assumptions = list(req.assumptions)
    if stale:
        assumptions.append(f"kitchen changed since the search ({run_snapshot_ref} -> {latest.ref()}"
                           + ("" if ref_changed else ", same id/version but edited content") + "); rechecked")
    if profile_changed:
        assumptions.append(f"capability profile changed since the search (now {prof.name}); rechecked")
    scenario = {k: v for k, v in (("snapshot", latest.scenario), ("profile", prof.scenario)) if v}
    for part in scenario.values():
        for a in part.get("assumptions", []):
            assumptions.append(f"SCENARIO ASSUMPTION (simulated, not measured): {a}")
    changed = original is not None and original.label != rec.label
    # steps and dependencies
    steps = [s for s in cand.steps if not s.optional and not (s.implied_by_ingredient and s.implied_by_ingredient in omit)]
    ids = [s.id for s in steps]
    if cand.edges:
        edges = [(a, b) for a, b in cand.edges if a in ids and b in ids]
        dep_source = "recipe_ir dependency edges (extracted, validated)"
    else:
        src = [s.id for s in steps if s.origin != "ingredient_list"]
        prep = [s.id for s in steps if s.origin == "ingredient_list"]
        edges = list(zip(src, src[1:])) + [(p, src[0]) for p in prep if src]
        dep_source = "source order (assumed sequential; ingredient-list preparation first)"
        assumptions.append("no extracted dependency graph: steps assumed to run in source order")
    cycle = find_cycle(ids, edges)
    cap = {r.constraint_id.rsplit(":", 1)[-1]: r for r in rec.results if r.dimension == "capability"}
    hsteps = []
    for s in steps:
        r = cap.get(s.id)
        hsteps.append(HandoffStep(id=s.id, text=s.text, operations=s.operations,
                                  depends_on=sorted(a for a, b in edges if b == s.id),
                                  capability=r.verdict if r else "pass",
                                  capability_notes=[r.explanation] if r else ["already in the needed state"]))
    unsupported = [h.id for h in hsteps if h.capability == "fail"]
    unknown_steps = [h.id for h in hsteps if h.capability == "unknown"]
    # requirements
    inv = {r.subject: r for r in rec.results if r.dimension == "inventory"}
    ingredients = []
    for i in cand.ingredients:
        if i.id in omit:
            continue
        r = inv.get(i.name)
        ingredients.append({"id": i.id, "source_line": i.raw, "name": i.name, "optional": i.optional,
                            "amount": i.quantity.amount, "unit": i.quantity.unit, "prep": i.prep,
                            "kitchen": r.verdict if r else ("optional" if i.optional else "n/a"),
                            "kitchen_note": r.explanation if r else None})
    equipment = [{"name": r.subject, "status": r.verdict, "note": r.explanation} for r in rec.results
                 if r.dimension == "equipment"]
    # Recipe IR is required for an eligible handoff: without a valid extraction the steps are a sentence pre-screen and
    # the dependency order is assumed. Failed or unavailable IR always blocks; it is never silently downgraded.
    if cand.ir is not None and cand.ir_status == "valid":
        ir_state = "valid"
    elif cand.ir_status and cand.ir_status != "valid":
        ir_state = f"failed: {cand.ir_status}"
    else:
        ir_state = "unavailable"
    blockers = list(rec.blockers)
    if ir_state != "valid":
        blockers.append(Blocker(dimension="extraction", verdict="unknown", constraint_id="handoff:recipe_ir", subject=None,
                                explanation=f"Recipe IR {ir_state}: steps and their order are not validated",
                                change_needed="run Recipe IR extraction on this recipe and get a valid result"))
    eligible = rec.label == "eligible" and not cycle and not unsupported and ir_state == "valid"
    job = None
    if cand.ir is not None:
        job = _compile_job(cand, prof)
    return PlanningHandoff(
        run_id=run_id, candidate_id=cand.id, variant_id=rec.variant_id, variant_changes=rec.variant_changes,
        recipe={"title": cand.title, "url": cand.url, "content_hash": cand.content_hash, "fetched_at": cand.fetched_at,
                "servings": cand.servings, "requested_servings": req.servings, "source_kind": cand.source_kind,
                "ir_status": cand.ir_status},
        snapshot=latest.ref(), profile=f"{prof.name} v{prof.version}",
        eligibility="eligible" if eligible else "blocked", label=rec.label,
        requirements={"ingredients": ingredients, "equipment": equipment}, steps=hsteps, dependency_source=dep_source,
        constraint_results=rec.results, assumptions=list(dict.fromkeys(assumptions)), remaining_blockers=blockers,
        validation={"schema_ok": True, "recipe_ir": ir_state, "cycles": cycle, "unsupported_steps": unsupported,
                    "unknown_capability_steps": unknown_steps, "stale_snapshot": stale,
                    "snapshot_fingerprint": latest.fingerprint(), "profile_changed": profile_changed,
                    "profile_fingerprint": prof.fingerprint(), "simulated_inputs": bool(scenario),
                    "label_changed_on_recheck": changed, "label_at_search": original.label if original else None,
                    "source_steps_mapped": all(h.text for h in hsteps),
                    "draft": not eligible},
        job=job, scenario=scenario or None)


def _compile_job(cand: RecipeCandidate, prof: CapabilityProfile) -> dict[str, Any] | None:
    """Rebuild recipe_ir's actions (instructions + feasibility) from the stored IR and compile the ChefBot job with
    every step kept (include_unsupported=True)."""
    try:
        from recipe_ir.actions import feasibility, instructions, load_skills
        from recipe_ir.adapters import from_text
        from recipe_ir.recipe_pipeline import validate
        from recipe_ir.schema import Recipe
        from recipe_ir.to_job import compile_job
        v = validate(Recipe.model_validate(cand.ir), from_text(cand.source_text))
        instr = instructions(v)
        try:
            skills = load_skills(prof.name)
        except FileNotFoundError:
            skills = {"name": prof.name, "verbs": {k: o.model_dump() for k, o in prof.operations.items()}}
        return compile_job({"instructions": instr, "feasibility": feasibility(instr, skills)}, include_unsupported=True)
    except Exception as e:      # the job is optional; its failure is reported, not hidden
        return {"error": f"{type(e).__name__}: {e}"}
