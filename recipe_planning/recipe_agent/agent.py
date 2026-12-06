"""The orchestrating loop: discover -> extract -> check -> diagnose -> revise the search (or ask) -> check again.

One agent, typed tools, deterministic checks. Strategies, under the SAME budget:
  loop      up to max_rounds rounds; each round's fetch share is spread so later, failure-informed queries get
            budget; revisions come from the blockers actually found (evidence in the trace)
  one_pass  the first round's queries only, all fetches spent on their results (the baseline)
Stops on: enough eligible results, round/fetch/time/cost budget, or no progress (a revision finds nothing new).
Hard constraints are never relaxed by the loop; a no-match run reports the conflicts and labeled next steps.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from .checks import LABEL_ORDER, evaluate_with_variants
from .contracts import (CapabilityProfile, KitchenSnapshot, MealRequest, RecipeCandidate, Recommendation, EvidenceRef)
from .extract import build_candidate, now_iso
from .trace import Tracer, dump
from .web import Query, normalize_url


@dataclass
class Budget:
    max_rounds: int = 3
    max_fetches: int = 12
    max_results: int = 3
    results_per_query: int = 8
    max_wall_s: float = 180.0
    max_cost_usd: float = 0.50
    max_conditional: int = 5


@dataclass
class RunResult:
    run_id: str
    strategy: str
    status: str                       # success | partial | no_match | needs_clarification
    stop_reason: str
    request: dict
    snapshot: dict
    profile: dict
    budget: dict
    rounds: list[dict] = field(default_factory=list)
    candidates: dict[str, dict] = field(default_factory=dict)
    recommendations: list[dict] = field(default_factory=list)
    shortlist: list[str] = field(default_factory=list)
    conditional: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    providers: dict[str, str] = field(default_factory=dict)
    started_at: str = ""
    scenario: dict[str, Any] | None = None   # active test-scenario assumptions (simulated snapshot / assumed profile)
    inputs: dict[str, str] = field(default_factory=dict)   # content fingerprints of the snapshot and profile checked
    parent_run: str | None = None            # for a recheck: the run whose candidates were re-evaluated

    def to_json(self) -> dict:
        return asdict(self)


DIET_LABEL = {"gluten_free": "gluten-free", "vegetarian": "vegetarian", "vegan": "vegan", "dairy_free": "dairy-free",
              "egg_free": "egg-free", "nut_free": "nut-free", "shellfish_free": "shellfish-free", "pork_free": "pork-free"}
SEARCH_ALTS = __import__("yaml").safe_load((Path(__file__).resolve().parent / "rules" / "diet_rules.yaml").read_text()).get("search_alternatives", {})
CAPABILITY_TERMS = {"bake": ("terms", "stovetop"), "preheat": ("terms", "stovetop"), "cut": ("terms", "no chop"),
                    "blend": ("exclude", "blender"), "knead": ("exclude", "dough")}


class QueryPlanner:
    """Deterministic query planning from the request, and revision from observed blockers. Swappable for an LLM
    planner with the same two methods; any planner's queries carry a rationale that cites the blockers."""

    def _base(self, req: MealRequest) -> tuple[list[str], list[str]]:
        terms = [DIET_LABEL.get(c.value, c.value) for c in req.hard() if c.kind == "diet"]
        terms += [DIET_LABEL.get(c.value, c.value) for c in req.soft() if c.kind == "diet"]   # a preference still guides search
        terms += [c.value for c in req.constraints if c.kind == "require_ingredient"]
        excl = [c.value for c in req.hard() if c.kind == "exclude_ingredient"]
        if any(c.kind == "avoid_equipment" and c.value == "oven" for c in req.hard()):
            terms.append("stovetop")
        if any(c.kind == "max_time" and float(c.value) <= 30 for c in req.constraints):
            terms.append("quick")
        terms += [c.value for c in req.hard() if c.kind in ("cuisine", "dish", "protein")]
        return list(dict.fromkeys(terms)), excl

    def initial(self, req: MealRequest) -> list[Query]:
        terms, excl = self._base(req)
        dish = [c.value for c in req.soft() if c.kind == "dish"]
        protein = [c.value for c in req.soft() if c.kind == "protein"]
        cuisine = [c.value for c in req.soft() if c.kind == "cuisine"]
        specific = terms + cuisine + protein + dish
        if not (dish or protein or cuisine):
            specific = specific + [req.meal or "dinner"]
        qs = [Query("q1", specific, excl, "request: hard constraints + stated preferences")]
        broad = terms + (dish or protein or [req.meal or "dinner"])
        if broad != specific:
            qs.append(Query("q2", broad, excl, "request: hard constraints + main dish/protein only (broader)"))
        return qs

    def revise(self, req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile, recs: list[Recommendation],
               used: set[str], n: int) -> tuple[list[Query], dict]:
        terms, excl = self._base(req)
        dish = [c.value for c in req.soft() if c.kind == "dish"] or [c.value for c in req.soft() if c.kind == "protein"] \
            or [req.meal or "dinner"]
        bad = [r for r in recs if r.label != "eligible"]
        diet_terms, missing, equip, caps, slow = Counter(), Counter(), Counter(), Counter(), 0
        for r in bad:
            for b in r.blockers:
                if b.dimension == "dietary":
                    m = re.search(r"'([^']+)'", b.explanation)
                    if m:
                        diet_terms[m.group(1)] += 1
                elif b.dimension == "inventory" and b.verdict == "fail" and b.subject:
                    missing[b.subject] += 1
                elif b.dimension == "equipment" and b.verdict == "fail" and b.subject:
                    equip[b.subject] += 1
                elif b.dimension == "capability" and b.verdict == "fail":
                    for op in CAPABILITY_TERMS:
                        if b.explanation.startswith(op) or f"; {op}" in b.explanation:
                            caps[op] += 1
                elif b.dimension == "request" and b.subject == "time" and b.verdict == "fail":
                    slow += 1
        diagnosis = {"non_eligible": len(bad), "dietary_terms": dict(diet_terms.most_common(5)),
                     "missing": dict(missing.most_common(5)), "equipment": dict(equip), "capability": dict(caps),
                     "too_slow": slow}
        hard_diets = {c.value for c in req.hard() if c.kind == "diet"}
        alt_terms: list[str] = []          # reviewed search hints (diet_rules.yaml search_alternatives), kitchen-held first
        for t, _ in diet_terms.most_common(3):
            for d in hard_diets:
                for alt in SEARCH_ALTS.get(d, {}).get(t, []):
                    held = any(alt.split()[-1] in i.name and i.facts.get(d) is True for i in snap.ingredients)
                    alt_terms.insert(0, alt) if held else alt_terms.append(alt)
        alt_terms = list(dict.fromkeys(alt_terms))
        used_items = Counter(r.subject for rec in recs for r in rec.results
                             if r.dimension == "inventory" and r.verdict == "pass" and r.subject
                             and "staple" not in r.explanation)
        have_words = {w for t in terms + dish for w in t.lower().split()}
        kitchen_main = [n for n, _ in used_items.most_common(6) if not set(n.lower().split()) & have_words][:2]
        missing = Counter({k: v for k, v in missing.items()
                           if any(b.subject == k and b.explanation.startswith("not in the kitchen")
                                  for rec in bad for b in rec.blockers)})
        out: list[Query] = []

        request_words = {w for c in req.constraints for w in c.value.lower().replace("_", " ").split()}

        def push(q: Query):
            q.terms = list(dict.fromkeys(q.terms))
            # never steer the search away from something the request asks for
            q.exclude = [x for x in dict.fromkeys(q.exclude) if not set(x.lower().split()) & request_words]
            if q.text() not in used and all(q.text() != o.text() for o in out):
                out.append(q)
        if diet_terms:
            top = [t for t, _ in diet_terms.most_common(2)]
            push(Query(f"q{n}", terms + dish + alt_terms[:1], excl + top,
                       f"{sum(diet_terms.values())} dietary blockers on {', '.join(top)}: exclude them"
                       + (f"; search hint '{alt_terms[0]}' (diet_rules search_alternatives)" if alt_terms else "")))
        if missing:
            top = [t for t, _ in missing.most_common(2)]
            push(Query(f"q{n + len(out)}", terms + dish + kitchen_main[:1], excl + top,
                       f"shortages of {', '.join(top)} in {sum(missing.values())} results: exclude them, use what the kitchen has"))
        if equip or caps:
            extra_t, extra_x = [], []
            for e in equip:
                if e == "oven":
                    extra_t.append("stovetop")
                else:
                    extra_x.append(e)
            for op in caps:
                kind, term = CAPABILITY_TERMS[op]
                (extra_t if kind == "terms" else extra_x).append(term)
            push(Query(f"q{n + len(out)}", terms + dish + list(dict.fromkeys(extra_t)), excl + list(dict.fromkeys(extra_x)),
                       f"equipment/capability blockers {dict(equip) | dict(caps)}: steer away from them"))
        short_qty = Counter(b.subject for r in bad for b in r.blockers
                            if b.dimension == "inventory" and b.verdict == "fail" and "short " in b.explanation)
        if short_qty:
            touched = {r.subject for rec in recs for r in rec.results if r.dimension == "inventory" and r.subject}
            fresh = [i.name for i in snap.ingredients if i.available and i.name not in touched
                     and not any(i.name in t or t in i.name for t in touched)]
            if fresh:
                push(Query(f"q{n + len(out)}", terms + fresh[:1], excl,
                           f"quantity shortages ({', '.join(k for k, _ in short_qty.most_common(3))}) for the requested "
                           f"servings: search around kitchen items no candidate used yet ({fresh[0]})"))
        if slow:
            push(Query(f"q{n + len(out)}", terms + ["quick"] + dish, excl, f"{slow} results over the time limit"))
        soft_terms = [c.value for c in req.soft() if c.kind in ("dish", "protein", "cuisine")]
        n_ok = len(recs) - len(bad)
        if soft_terms and n_ok == 0 and recs:
            # nothing qualifies with the preferences in the query: search on the hard constraints alone. The soft
            # preferences still rank the results; the missed ones are reported. Hard constraints are never dropped.
            push(Query(f"q{n + len(out)}", (terms or [req.meal or "dinner"]) + kitchen_main[:1], excl,
                       f"0 eligible with preferences {soft_terms} in the query: searching without them (still used for ranking)"))
        if not out and bad:
            push(Query(f"q{n + len(out)}", terms + dish + kitchen_main, excl, "no specific blocker pattern: search around the kitchen's main items"))
        return out[:2], diagnosis


def _rank(recs: list[Recommendation]) -> list[Recommendation]:
    return sorted(recs, key=lambda r: (LABEL_ORDER.index(r.label), sum(b.verdict == "fail" for b in r.blockers),
                                       len(r.blockers), -r.preference["score"], -r.preference["kitchen_use"], r.title))


def _next_steps(recs: list[Recommendation], req: MealRequest) -> list[str]:
    steps = []
    for r in _rank(recs)[:4]:
        if r.label == "missing_ingredients":
            steps.append(f"[conditional] {r.title}: " + "; ".join(b.change_needed for b in r.blockers))
        elif r.label in ("needs_assistance", "needs_clarification"):
            steps.append(f"[{r.label}] {r.title}: " + "; ".join(dict.fromkeys(b.change_needed for b in r.blockers))[:300])
    hard = [c for c in req.hard()]
    if hard:
        steps.append("[your choice] the loop kept every hard constraint (" + ", ".join(f"{c.kind} {c.value}" for c in hard)
                     + "); changing one is your decision, not the agent's")
    return steps


def run_agent(req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile, search, fetcher, *,
              strategy: str = "loop", budget: Budget | None = None, interpreter=None, planner: QueryPlanner | None = None,
              run_dir: Path | None = None, run_id: str | None = None) -> tuple[RunResult, Tracer]:
    budget = budget or Budget()
    planner = planner or QueryPlanner()
    t_start = time.perf_counter()
    rid = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{hashlib.sha256((req.text + snap.ref() + strategy).encode()).hexdigest()[:6]}"
    tr = Tracer(rid, run_dir / "trace.jsonl" if run_dir else None)
    res = RunResult(rid, strategy, "partial", "", dump(req), dump(snap), dump(prof), asdict(budget), started_at=now_iso(),
                    providers={"search": getattr(search, "name", "?"), "fetch": getattr(fetcher, "name", "?"),
                               "extract": getattr(interpreter, "model", "cue pre-screen") if interpreter else "cue pre-screen"})
    root = tr.event("parse_request", f"{len(req.hard())} hard, {len(req.soft())} soft constraints; servings {req.servings}",
                    constraint_ids=[c.id for c in req.constraints], output=dump(req),
                    evidence=[EvidenceRef(kind="request", text=c.source_text) for c in req.constraints])
    tr.event("load_snapshot", f"kitchen {snap.ref()}: {len(snap.ingredients)} ingredients, {len(snap.equipment)} equipment",
             parent=root, output={"ref": snap.ref(), "captured_at": snap.captured_at})
    tr.event("load_profile", f"capability profile {prof.name} v{prof.version} ({prof.environment})", parent=root,
             output={"name": prof.name, "environment": prof.environment, "evidence": prof.evidence})
    _scenario_event(res, snap, prof, tr, root)
    blocking = [q for q in req.clarifications if q.blocking]
    if blocking:
        res.status, res.stop_reason = "needs_clarification", "blocking question before search"
        res.next_steps = [q.question for q in blocking]
        tr.event("clarify", f"{len(blocking)} blocking question(s); no search until answered", parent=root,
                 constraint_ids=[c for q in blocking for c in q.about], output=[dump(q) for q in blocking])
        _save(res, run_dir, t_start, 0, 0, 0, interpreter)
        return res, tr

    seen: set[str] = set()
    used_queries: set[str] = set()
    recs: dict[str, Recommendation] = {}
    cands: dict[str, RecipeCandidate] = {}
    fetches = searches = fetch_errors = 0
    no_progress = 0
    queries = planner.initial(req)
    rounds = 1 if strategy == "one_pass" else budget.max_rounds
    stop = ""
    for rnd in range(1, rounds + 1):
        rnode = tr.event("round", f"round {rnd}: {len(queries)} queries", parent=root, output=[asdict(q) for q in queries])
        pool: list[tuple[int, str, str]] = []
        rinfo = {"round": rnd, "queries": [], "fetched": []}
        for q in queries:
            used_queries.add(q.text())
            t0 = time.perf_counter()
            results = search.search(q, budget.results_per_query)
            searches += 1
            err = getattr(search, "last_error", None)
            tr.event("search", f"'{q.text()}' -> {len(results)} results ({q.rationale})", parent=rnode, t0=t0,
                     input=asdict(q), output=[asdict(r) for r in results], error=err if not results else None)
            rinfo["queries"].append({**asdict(q), "text": q.text(), "results": [r.url for r in results]})
            for r in results:
                pool.append((r.rank, q.id, r.url))
        pool.sort()
        remaining = budget.max_fetches - fetches
        share = remaining if (strategy == "one_pass" or rnd == rounds) else min(remaining, math.ceil(budget.max_fetches / rounds))
        new_this_round = 0
        found_by: dict[str, list[str]] = {}
        for _, qid, url in pool:
            found_by.setdefault(normalize_url(url), []).append(qid)
        for _, qid, url in pool:
            key = normalize_url(url)
            if key in seen:
                continue
            if share <= 0 or fetches >= budget.max_fetches:
                break
            if time.perf_counter() - t_start > budget.max_wall_s:
                stop = "wall-time budget"
                break
            seen.add(key)
            t0 = time.perf_counter()
            fr = fetcher.fetch(url)
            fetches += 1
            share -= 1
            if fr.error or not fr.body:
                fetch_errors += 1
                tr.event("fetch", f"fetch failed: {fr.error}", parent=rnode, t0=t0, input={"url": url}, error=fr.error)
                rinfo["fetched"].append({"url": url, "error": fr.error})
                continue
            fe = tr.event("fetch", f"fetched {len(fr.body)} chars ({fr.content_type})", parent=rnode, t0=t0,
                          input={"url": url}, output={"status": fr.status, "bytes": len(fr.body)})
            t0 = time.perf_counter()
            cost0 = interpreter.meter.cost if interpreter is not None and getattr(interpreter, "meter", None) else 0.0
            try:
                cand = build_candidate(url, fr.body, content_type=fr.content_type, interpreter=interpreter,
                                       found_by=found_by.get(key, [qid]))
            except Exception as e:     # malformed content is a traced result, not a crash
                fetch_errors += 1
                tr.event("extract", f"extraction crashed: {type(e).__name__}", parent=fe, t0=t0, input={"url": url},
                         error=f"{type(e).__name__}: {str(e)[:300]}")
                continue
            cost1 = interpreter.meter.cost if interpreter is not None and getattr(interpreter, "meter", None) else 0.0
            if cand.id in cands:      # same page under another URL form
                continue
            cands[cand.id] = cand
            new_this_round += 1
            tr.event("extract", f"'{cand.title}': {len(cand.ingredients)} ingredients, {len(cand.steps)} steps, "
                     f"{len(cand.equipment)} equipment; source {cand.source_kind}"
                     + (f"; IR {cand.ir_status}" if cand.ir_status else "") + (f"; FLAGS {len(cand.flags)}" if cand.flags else ""),
                     parent=fe, candidate_id=cand.id, t0=t0, cost_usd=round(cost1 - cost0, 5) if interpreter else None,
                     output={"title": cand.title, "servings": cand.servings, "total_time_min": cand.total_time_min,
                             "ingredients": [i.raw for i in cand.ingredients], "equipment": [e.name for e in cand.equipment],
                             "extraction_errors": cand.extraction_errors, "flags": cand.flags, "unknowns": cand.unknowns},
                     evidence=[EvidenceRef(kind="page", text=f, where=url) for f in cand.flags])
            t0 = time.perf_counter()
            rec = evaluate_with_variants(cand, req, snap, prof)
            recs[cand.id] = rec
            fails = [b for b in rec.blockers if b.verdict == "fail"]
            unks = [b for b in rec.blockers if b.verdict == "unknown"]
            tr.event("check", f"{rec.label}: dims {rec.dimensions}; {len(fails)} fail, {len(unks)} unknown"
                     + (f"; variant {rec.variant_changes}" if rec.variant_changes else ""),
                     parent=fe, candidate_id=cand.id, t0=t0,
                     constraint_ids=sorted({r.constraint_id for r in rec.results}),
                     output={"label": rec.label, "dimensions": rec.dimensions,
                             "blockers": [dump(b) for b in rec.blockers][:20]},
                     evidence=[e for b in rec.results if b.verdict != "pass" for e in b.evidence][:12])
            rinfo["fetched"].append({"url": url, "candidate": cand.id, "label": rec.label})
        res.rounds.append(rinfo)
        n_ok = sum(r.label == "eligible" for r in recs.values())
        cost = interpreter.meter.cost if interpreter is not None and getattr(interpreter, "meter", None) else 0.0
        if stop:
            break
        if n_ok >= budget.max_results:
            stop = f"enough eligible results ({n_ok})"
            break
        if fetches >= budget.max_fetches:
            stop = "fetch budget"
            break
        if cost >= budget.max_cost_usd:
            stop = "cost budget"
            break
        if new_this_round == 0:
            no_progress += 1
            if no_progress >= 2 or strategy == "one_pass":
                stop = "no progress"
                break
        else:
            no_progress = 0
        if rnd == rounds:
            stop = "round budget" if strategy == "loop" else "single pass"
            break
        t0 = time.perf_counter()
        queries, diagnosis = planner.revise(req, snap, prof, list(recs.values()), used_queries, len(used_queries) + 1)
        tr.event("diagnose", f"{diagnosis['non_eligible']} non-eligible; dietary {diagnosis['dietary_terms']}, missing "
                 f"{diagnosis['missing']}, equipment {diagnosis['equipment']}, capability {diagnosis['capability']}",
                 parent=rnode, t0=t0, output=diagnosis)
        for q in queries:
            tr.event("revise_query", f"{q.text()}  <- {q.rationale}", parent=rnode, input=diagnosis, output=asdict(q),
                     constraint_ids=[c.id for c in req.hard()])
        if not queries:
            stop = "no progress (no new query from the blockers)"
            break
    finalize(res, recs, cands, req, budget, tr, root, stop)
    _save(res, run_dir, t_start, searches, fetches, fetch_errors, interpreter)
    return res, tr


def _scenario_event(res: RunResult, snap: KitchenSnapshot, prof: CapabilityProfile, tr: Tracer, root: str) -> None:
    res.inputs = {"snapshot": snap.fingerprint(), "profile": prof.fingerprint()}
    scen = {k: v for k, v in (("snapshot", snap.scenario), ("profile", prof.scenario)) if v}
    res.scenario = scen or None
    if scen:
        tr.event("scenario", "SIMULATED inputs: " + "; ".join(a for v in scen.values() for a in v.get("assumptions", [])),
                 parent=root, output=scen)


def finalize(res: RunResult, recs: dict, cands: dict, req: MealRequest, budget: Budget, tr: Tracer, root: str,
             stop: str | None) -> None:
    """Rank, group and label results (shared by the search loop and by a recheck of existing candidates)."""
    ranked = _rank(list(recs.values()))
    eligible = [r for r in ranked if r.label == "eligible"][:budget.max_results]
    conditional = [r for r in ranked if r.label in ("missing_ingredients", "needs_assistance", "needs_clarification")]
    excluded = [r for r in ranked if r.label == "excluded"]
    for i, r in enumerate(eligible, 1):
        r.rank = i
    res.recommendations = [dump(r) for r in ranked]
    res.candidates = {k: dump(v) for k, v in cands.items()}
    res.shortlist = [r.candidate_id for r in eligible]
    res.conditional = [r.candidate_id for r in conditional[:budget.max_conditional]]
    res.excluded = [r.candidate_id for r in excluded]
    res.stop_reason = stop or "done"
    res.status = "success" if len(eligible) >= budget.max_results else ("partial" if eligible else "no_match")
    res.next_steps = _next_steps(ranked, req) if len(eligible) < budget.max_results else []
    tr.event("rank", f"{len(eligible)} eligible shown, {len(conditional)} conditional, {len(excluded)} excluded; stop: {res.stop_reason}",
             parent=root, output={"shortlist": res.shortlist, "conditional": res.conditional, "excluded": res.excluded,
                                  "status": res.status},
             constraint_ids=[c.id for c in req.hard()])


def recheck_candidates(parent: dict, req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile, *,
                       run_dir: Path, run_id: str) -> tuple[RunResult, Tracer]:
    """Re-run the normal checks on a saved run's candidates (no new search or fetch) against new inputs: an edited
    kitchen, another profile, or a test scenario. Same evaluate() and ranking as the search loop."""
    t_start = time.perf_counter()
    budget = Budget(**{k: v for k, v in parent.get("budget", {}).items() if k in Budget.__dataclass_fields__})
    tr = Tracer(run_id, run_dir / "trace.jsonl")
    res = RunResult(run_id, parent["strategy"], "partial", "", dump(req), dump(snap), dump(prof), asdict(budget),
                    started_at=now_iso(), providers={**parent.get("providers", {}), "recheck_of": parent["run_id"]},
                    parent_run=parent["run_id"])
    root = tr.event("recheck", f"re-evaluating {len(parent['candidates'])} candidates from run {parent['run_id']} "
                    f"against {snap.ref()} / {prof.name} (no new search)", constraint_ids=[c.id for c in req.constraints],
                    output={"parent_run": parent["run_id"]})
    tr.event("load_snapshot", f"kitchen {snap.ref()}: {len(snap.ingredients)} ingredients, {len(snap.equipment)} equipment",
             parent=root, output={"ref": snap.ref(), "fingerprint": snap.fingerprint()})
    tr.event("load_profile", f"capability profile {prof.name} v{prof.version} ({prof.environment})", parent=root,
             output={"name": prof.name, "environment": prof.environment})
    _scenario_event(res, snap, prof, tr, root)
    cands = {k: RecipeCandidate.model_validate(v) for k, v in parent["candidates"].items()}
    recs = {}
    for cid, c in cands.items():
        t0 = time.perf_counter()
        r = evaluate_with_variants(c, req, snap, prof)
        recs[cid] = r
        tr.event("check", f"{r.label}" + (f" (was {_label_of(parent, cid)})" if _label_of(parent, cid) not in (None, r.label) else ""),
                 parent=root, candidate_id=cid, t0=t0, constraint_ids=[x.constraint_id for x in r.results],
                 output={"label": r.label, "dimensions": r.dimensions, "was": _label_of(parent, cid)})
    finalize(res, recs, cands, req, budget, tr, root, "recheck complete")
    res.metrics = {"searches": 0, "fetches": 0, "fetch_errors": 0, "candidates": len(cands),
                   "wall_s": round(time.perf_counter() - t_start, 3), "recheck": True}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(json.dumps(res.to_json(), indent=1))
    return res, tr


def _label_of(parent: dict, cid: str) -> str | None:
    return next((r["label"] for r in parent.get("recommendations", []) if r["candidate_id"] == cid), None)


def _save(res: RunResult, run_dir: Path | None, t_start, searches, fetches, fetch_errors, interpreter):
    m = {"searches": searches, "fetches": fetches, "fetch_errors": fetch_errors,
         "candidates": len(res.candidates), "wall_s": round(time.perf_counter() - t_start, 3)}
    if interpreter is not None and getattr(interpreter, "meter", None):
        m["llm"] = interpreter.meter.totals()
    res.metrics = m
    if run_dir:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "result.json").write_text(json.dumps(res.to_json(), indent=1))
