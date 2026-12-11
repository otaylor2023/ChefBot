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
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from .checks import LABEL_ORDER, equipment_conflicts, evaluate_with_variants
from .contracts import (CapabilityProfile, KitchenSnapshot, MealRequest, RecipeCandidate, Recommendation, EvidenceRef)
from .extract import build_candidate, now_iso
from .trace import Tracer, dump
from .pages import classify, roundup_links, skip_reason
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
    max_roundups: int = 3          # roundup pages expanded per run
    max_roundup_links: int = 4     # individual-recipe links followed per roundup
    max_ir: int = 9                # Recipe IR extractions per run (shortlist + recovery), each also budget-checked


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
    # failure taxonomy: retrieval (search errors, empty searches, failed fetches) vs per-candidate outcomes
    retrieval: dict[str, Any] = field(default_factory=lambda: {"search_errors": [], "empty_searches": 0,
                                                               "fetch_failures": [], "extraction_crashes": []})
    outcomes: dict[str, int] = field(default_factory=dict)
    why: str = ""                            # one sentence: the main reason for the status
    parent_run: str | None = None            # for a recheck: the run whose candidates were re-evaluated
    parse: dict | None = None                # which request parser ran, its model calls and its corrections
    semantic: dict | None = None             # Recipe IR extraction on the shortlist: which candidates, calls, cost
    # time to first (preliminary) results vs time until detailed validation (Recipe IR) finished, from run start
    timing: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


DIET_LABEL = {"gluten_free": "gluten-free", "vegetarian": "vegetarian", "vegan": "vegan", "dairy_free": "dairy-free",
              "egg_free": "egg-free", "nut_free": "nut-free", "shellfish_free": "shellfish-free", "pork_free": "pork-free"}
# "pork-free" is rarely a page label and as a search word pulls up pork pages: steer with an exclusion instead
DIET_SEARCH_EXCLUDE = {"pork_free": "pork", "shellfish_free": "shellfish"}
SEARCH_ALTS = __import__("yaml").safe_load((Path(__file__).resolve().parent / "rules" / "diet_rules.yaml").read_text()).get("search_alternatives", {})
CAPABILITY_TERMS = {"bake": ("terms", "stovetop"), "preheat": ("terms", "stovetop"), "cut": ("terms", "no chop"),
                    "blend": ("exclude", "blender"), "knead": ("exclude", "dough")}


JUNK_TERMS = re.compile(r"\b(view|recipe|recipes|save|saved|email|sign|subscribe|price|original|quick view|print|pin|share|"
                        r"cookies policy|menu|click|more|jump|rate|review|comment|newsletter|of \d+)\b", re.I)


STAPLE_WORDS = {"garlic", "onion", "salt", "pepper", "oil", "butter", "water", "sugar", "flour", "vinegar", "shallot",
                "lemon", "lime", "ginger", "stock", "broth", "milk", "egg", "eggs", "parsley", "cilantro"}
from .request import FOOD_WORDS, intent_words, requested_equipment  # noqa: E402  (shared with ranking)


class QueryPlanner:
    """Deterministic query planning from the request, and revision from observed blockers. Swappable for an LLM
    planner with the same two methods; any planner's queries carry a rationale that cites the blockers."""

    def _base(self, req: MealRequest) -> tuple[list[str], list[str]]:
        diets = [c.value for c in req.hard() if c.kind == "diet"] + [c.value for c in req.soft() if c.kind == "diet"]
        terms = [DIET_LABEL.get(d, d) for d in diets if d not in DIET_SEARCH_EXCLUDE]   # a soft diet still guides search
        terms += [c.value for c in req.constraints if c.kind == "require_ingredient"]
        excl = [c.value for c in req.hard() if c.kind == "exclude_ingredient"]
        excl += [DIET_SEARCH_EXCLUDE[d] for d in diets if d in DIET_SEARCH_EXCLUDE]
        if any(c.kind == "avoid_equipment" and c.value == "oven" for c in req.hard()):
            terms.append("stovetop")
        if any(c.kind == "max_time" and float(c.value) <= 30 for c in req.constraints):
            terms.append("quick")
        terms += [c.value for c in req.hard() if c.kind in ("cuisine", "dish", "protein")]
        if req.variety and req.variety.mode == "different" and req.variety.force == "hard":
            excl = excl + [a for a in req.variety.avoid if a not in excl]
        return list(dict.fromkeys(terms)), excl

    def initial(self, req: MealRequest) -> list[Query]:
        terms, excl = self._base(req)
        dish = [c.value for c in req.soft() if c.kind == "dish"]
        protein = [c.value for c in req.soft() if c.kind == "protein"]
        cuisine = [c.value for c in req.soft() if c.kind == "cuisine"]
        iw = intent_words(req)                     # earlier meals never steer search (masked inside intent_words)
        style = [w for w in iw if w not in FOOD_WORDS][:2]
        equip = [e for e in requested_equipment(req) if e not in terms]      # "slow cooker chili": keep the equipment
        have = " ".join(terms + cuisine + protein + dish + style + equip).lower()
        extra = [w for w in iw if w in FOOD_WORDS and not re.search(r"\b" + re.escape(w) + r"\b", have)][:2]
        specific = terms + cuisine + protein + dish + equip + style + extra
        if not (dish or protein or cuisine or extra):
            specific = specific + [req.meal or "dinner"]
        v = req.variety
        steer = [a for a in (v.avoid if v and v.mode == "different" else []) if a not in specific]
        qs = [Query("q1", specific, excl + steer, "request: hard constraints + stated preferences"
                    + (f"; steering away from {', '.join(steer)} (variety: {v.source_text})" if steer else ""))]
        broad = terms + (dish or protein or extra[:1] or [req.meal or "dinner"])
        if broad != specific:
            qs.append(Query("q2", broad, excl, "request: hard constraints + main dish/protein only (broader)"))
        return qs

    def revise(self, req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile, recs: list[Recommendation],
               used: set[str], n: int) -> tuple[list[Query], dict]:
        terms, excl = self._base(req)
        food = [w for w in intent_words(req) if w in FOOD_WORDS]
        dish = [c.value for c in req.soft() if c.kind == "dish"] or [c.value for c in req.soft() if c.kind == "protein"] \
            or food[:1] or [req.meal or "dinner"]
        bad = [r for r in recs if r.label != "eligible" and r.dimensions.get("extraction") != "unknown"]
        diet_terms, missing, equip, caps, slow = Counter(), Counter(), Counter(), Counter(), 0
        plausible = lambda t: bool(t) and len(t) >= 3 and re.fullmatch(r"[a-z][a-z \-]{1,40}", t) is not None \
            and not JUNK_TERMS.search(t)
        for r in bad:
            for b in r.blockers:
                if b.dimension == "dietary":
                    m = re.search(r"'([^']+)'", b.explanation)
                    if m and plausible(m.group(1)):
                        diet_terms[m.group(1)] += 1
                elif b.dimension == "inventory" and b.verdict == "fail" and plausible(b.subject):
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
        kitchen_main = [n for n, _ in used_items.most_common(8) if not set(n.lower().split()) & have_words
                        and not set(n.lower().split()) & STAPLE_WORDS][:2]
        missing = Counter({k: v for k, v in missing.items()
                           if any(b.subject == k and b.explanation.startswith("not in the kitchen")
                                  for rec in bad for b in rec.blockers)})
        out: list[Query] = []

        request_words = {w for c in req.constraints if c.kind != "diet" for w in c.value.lower().replace("_", " ").split()}
        request_words |= {w for t in intent_words(req) + requested_equipment(req) for w in t.split()}   # "chili" -> keep "chili powder"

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
                elif e.lower() not in req.text.lower():   # equipment the user asked for is never steered away from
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
        if not bad and recs is not None:
            # nothing readable came back (list pages, blocked sites, unparseable pages): retry with "recipe" in the
            # query, which favors single-recipe pages over collections. No blocker pattern exists to use.
            push(Query(f"q{n + len(out)}", terms + dish + ["recipe"], excl,
                       "no readable recipe page in this round: retrying with 'recipe' to favor single-recipe pages"))
        if not out and bad:
            push(Query(f"q{n + len(out)}", terms + dish + kitchen_main, excl, "no specific blocker pattern: search around the kitchen's main items"))
        return out[:2], diagnosis


def _rank(recs: list[Recommendation]) -> list[Recommendation]:
    # within a label, relevance to what was asked comes before how many kitchen shortfalls a recipe has
    return sorted(recs, key=lambda r: (LABEL_ORDER.index(r.label),
                                       -(len(r.preference.get("matched", [])) - len(r.preference.get("missed", []))),
                                       sum(b.verdict == "fail" for b in r.blockers),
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
              run_dir: Path | None = None, run_id: str | None = None, parse_info: dict | None = None,
              shortlist_extractor=None, shortlist_k: int = 3, progress=None) -> tuple[RunResult, Tracer]:
    """shortlist_extractor: a factory () -> Recipe IR Interpreter. When given, every page is ingested cheaply
    (structured data + cue pre-screen) and only the top `shortlist_k` readable, non-excluded candidates get
    semantic extraction, inside each round (its findings drive recovery). `interpreter` (extract every page) stays for
    compatibility. progress: optional callable(dict) given preliminary cards as soon as a round's checks finish and
    an update after every Recipe IR result (the app shows these while the run continues)."""
    budget = budget or Budget()
    planner = planner or QueryPlanner()
    t_start = time.perf_counter()
    rid = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{hashlib.sha256((req.text + snap.ref() + strategy).encode()).hexdigest()[:6]}"
    req = _with_kitchen_notes(req, snap)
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
    if parse_info:
        res.parse = parse_info
        pe = tr.event("parser", f"request parser: {parse_info['parser']}" + (f"; corrections: {'; '.join(parse_info['corrections'])}"
                      if parse_info.get("corrections") else ""), parent=root, output=parse_info)
        for c in parse_info.get("calls", []):
            tr.event("model_call", f"{c['purpose']}: {c['model']} ${c.get('cost_usd') or 0:.5f}, {c.get('latency_s')} s, "
                     f"{c.get('input_tokens')}+{c.get('output_tokens')} tokens", parent=pe, output=c, cost_usd=c.get("cost_usd"))
    for q in req.clarifications:
        if q.id.startswith("k:"):
            tr.event("conflict", q.question, parent=root, output=dump(q))
    blocking = [q for q in req.clarifications if q.blocking]
    if blocking:
        res.status, res.stop_reason = "needs_clarification", "blocking question before search"
        res.why = "the request needs an answer before searching (nothing was retrieved)"
        res.next_steps = [q.question for q in blocking]
        tr.event("clarify", f"{len(blocking)} blocking question(s); no search until answered", parent=root,
                 constraint_ids=[c for q in blocking for c in q.about], output=[dump(q) for q in blocking])
        _save(res, run_dir, t_start, 0, 0, 0, interpreter)
        return res, tr

    seen: set[str] = set()
    bodies: dict[str, tuple[str, str, str]] = {}          # candidate id -> (url, page, content type), for the shortlist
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
            if not results:
                res.retrieval["empty_searches"] += 1
                if err:
                    res.retrieval["search_errors"].append({"query": q.text(), "error": str(err)[:200]})
            tr.event("search", f"'{q.text()}' -> {len(results)} results ({q.rationale})", parent=rnode, t0=t0,
                     input={**asdict(q), "provider": res.providers["search"], **(getattr(search, "last_meta", None) or {})},
                     output=[asdict(r) for r in results], error=err if not results else None)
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
        queue = deque((qid, url, None) for _, qid, url in pool)
        while queue:
            qid, url, via = queue.popleft()
            key = normalize_url(url)
            if key in seen:
                continue
            why = skip_reason(url)
            if why:
                seen.add(key)
                res.retrieval.setdefault("skipped", []).append({"url": url, "reason": why})
                tr.event("skip", f"skipped {url}: {why}", parent=rnode, input={"url": url, "query": qid})
                rinfo["fetched"].append({"url": url, "skipped": why})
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
                res.retrieval["fetch_failures"].append({"url": url, "error": fr.error or "empty body"})
                tr.event("fetch", f"fetch failed: {fr.error}", parent=rnode, t0=t0, input={"url": url}, error=fr.error)
                rinfo["fetched"].append({"url": url, "error": fr.error})
                continue
            kind, pinfo = classify(url, fr.body) if "html" in (fr.content_type or "html") else ("other", {})
            fe = tr.event("fetch", f"fetched {len(fr.body)} chars ({fr.content_type}); page: {kind}"
                          + (f" via roundup {via}" if via else ""), parent=rnode, t0=t0,
                          input={"url": url, "via": via}, output={"status": fr.status, "bytes": len(fr.body), "page": kind,
                                                                  "page_reason": pinfo.get("reason")})
            if kind == "roundup":
                rlog = res.retrieval.setdefault("roundups", [])
                if len(rlog) >= budget.max_roundups or via:
                    rlog.append({"url": url, "title": pinfo.get("title"), "reason": pinfo["reason"], "followed": [],
                                 "note": "not expanded (roundup limit)" if not via else "roundup reached from a roundup; not expanded"})
                    tr.event("roundup", f"roundup not expanded: {url}", parent=fe, input={"url": url})
                    rinfo["fetched"].append({"url": url, "roundup": True, "followed": []})
                    continue
                terms = [t for q in queries if q.id == qid for t in q.terms] or [c.value for c in req.soft()]
                links = [d for d in roundup_links(url, fr.body, terms, budget.max_roundup_links * 2)
                         if normalize_url(d["url"]) not in seen][:budget.max_roundup_links]
                rlog.append({"url": url, "title": pinfo.get("title"), "reason": pinfo["reason"],
                             "followed": [d["url"] for d in links]})
                tr.event("roundup", f"roundup page ({pinfo['reason']}): following {len(links)} recipe link(s)", parent=fe,
                         input={"url": url, "title": pinfo.get("title")}, output=links)
                rinfo["fetched"].append({"url": url, "roundup": True, "followed": [d["url"] for d in links]})
                share += min(len(links), 1)   # the roundup itself does not use up the round's share of fetches
                for d in reversed(links):
                    queue.appendleft((qid, d["url"], url))
                    found_by.setdefault(normalize_url(d["url"]), []).append(qid)
                continue
            t0 = time.perf_counter()
            cost0 = interpreter.meter.cost if interpreter is not None and getattr(interpreter, "meter", None) else 0.0
            try:
                cand = build_candidate(url, fr.body, content_type=fr.content_type, interpreter=interpreter,
                                       found_by=found_by.get(key, [qid]))
            except Exception as e:     # malformed content is a traced result, not a crash
                fetch_errors += 1
                res.retrieval["extraction_crashes"].append({"url": url, "error": f"{type(e).__name__}: {str(e)[:150]}"})
                tr.event("extract", f"extraction crashed: {type(e).__name__}", parent=fe, t0=t0, input={"url": url},
                         error=f"{type(e).__name__}: {str(e)[:300]}")
                continue
            cost1 = interpreter.meter.cost if interpreter is not None and getattr(interpreter, "meter", None) else 0.0
            if via:
                cand.found_via = [via]
            if cand.id in cands:      # same page under another URL form
                if via and via not in cands[cand.id].found_via:
                    cands[cand.id].found_via.append(via)
                continue
            cands[cand.id] = cand
            bodies[cand.id] = (url, fr.body, fr.content_type)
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
            try:
                rec = evaluate_with_variants(cand, req, snap, prof)
            except Exception as e:     # one bad page must not end the run: record it as an extraction crash
                res.retrieval["extraction_crashes"].append({"url": url, "error": f"check crashed: {type(e).__name__}: {str(e)[:150]}"})
                tr.event("check", f"check crashed: {type(e).__name__}", parent=fe, candidate_id=cand.id, t0=t0,
                         error=f"{type(e).__name__}: {str(e)[:300]}")
                del cands[cand.id]
                continue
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
            rinfo["fetched"].append({"url": url, "candidate": cand.id, "label": rec.label, "via": via})
        res.rounds.append(rinfo)
        if recs and "first_results_s" not in res.timing:
            res.timing["first_results_s"] = round(time.perf_counter() - t_start, 1)
        _emit(res, recs, cands, "preliminary", t_start, progress)
        if shortlist_extractor is not None:
            # Recipe IR inside the loop: its findings decide whether to stop, try the next candidates, or revise
            _ir_round(res, recs, cands, bodies, req, snap, prof, shortlist_extractor, shortlist_k, budget, tr, rnode, run_dir, rnd, t_start,
                      progress)
            n_ok = sum(r.label == "eligible" for cid, r in recs.items() if cid in res.semantic["extracted"])
        else:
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
        if shortlist_extractor is not None:
            diagnosis["recipe_ir_findings"] = res.semantic.get("findings", [])[-6:]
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


EST_IR_USD = 0.015


def _emit(res, recs, cands, phase, t_start, progress, pending=()) -> None:
    """Progress for the app: the current ranking with each card marked validated (Recipe IR valid), pending (IR
    running) or preliminary (cue pre-screen only)."""
    if progress is None:
        return
    S = res.semantic or {}
    done = set(S.get("extracted") or [])
    tried = {c.get("candidate") for c in S.get("calls") or []}
    cards = []
    for r in _rank(list(recs.values()))[:12]:
        cid = r.candidate_id
        state = ("validated" if cid in done else "checking" if cid in pending else
                 "ir_failed" if cid in tried else "preliminary")
        cards.append({"candidate_id": cid, "title": r.title, "url": r.url, "label": r.label, "check": state,
                      "ir_status": cands[cid].ir_status if cid in cands else None,
                      "blockers": [b.explanation for b in r.blockers][:3],
                      "matched": r.preference.get("matched", []), "missed": r.preference.get("missed", [])})
    try:
        progress({"phase": phase, "elapsed_s": round(time.perf_counter() - t_start, 1), "timing": dict(res.timing),
                  "cards": cards, "ir_cost_usd": S.get("cost_usd", 0.0), "findings": len(S.get("findings") or [])})
    except Exception:                                 # progress display must never break a run
        pass


def _readable(cands, bodies, cid):
    return cid in bodies and cands[cid].ingredients and not cands[cid].extraction_errors


def _ir_round(res, recs, cands, bodies, req, snap, prof, factory, k, budget, tr, parent, run_dir, rnd, t_start,
              progress=None) -> None:
    """Recipe IR for one search round, with recovery:
      1. round 1: the top-k readable, non-excluded candidates (by the ranking the user sees);
      2. then, while fewer than max_results candidates are eligible WITH Recipe IR, the next preliminary-eligible
         candidates (the pre-screen says eligible but the steps are not validated yet), k at a time.
    Candidates that IR disqualifies are recorded as findings; the loop's revise step sees them (the diagnosis carries
    them) so the next search is planned from validated blockers. The request is never changed. Every extraction is
    budget-checked (model ledger) and capped by budget.max_ir."""
    if res.semantic is None:
        res.semantic = {"k": k, "extracted": [], "calls": [], "findings": [], "batches": [], "cost_usd": 0.0, "wall_s": 0.0,
                        "note": "only these candidates have Recipe IR steps and dependencies; all others are a cue-based "
                                "pre-screen (capability compatibility is preliminary for them)"}
    S = res.semantic
    def room():
        return budget.max_ir - len([c for c in S["calls"] if c.get("candidate")])

    def validated_ok():
        return sum(recs[c].label == "eligible" for c in S["extracted"])

    if not any(c.get("candidate") for c in S["calls"]):      # first batch (round 1, or the first round with pages)
        ranked = _rank(list(recs.values()))
        pick = [r for r in ranked if r.label != "excluded" and _readable(cands, bodies, r.candidate_id)][:min(k, room())]
        if pick:
            _extract_batch(res, recs, cands, bodies, req, snap, prof, factory, pick, tr, parent, run_dir,
                           f"round {rnd}: top {len(pick)} candidates", t_start, progress)
    while validated_ok() < budget.max_results and room() > 0:
        tried = {c.get("candidate") for c in S["calls"]} | set(S["extracted"])
        ranked = _rank(list(recs.values()))
        nxt = [r for r in ranked if r.label == "eligible" and r.candidate_id not in tried
               and _readable(cands, bodies, r.candidate_id)][:min(k, room())]
        if not nxt:
            break
        why = ("Recipe IR disqualified " + ", ".join(f"'{f['title'][:30]}'" for f in S["findings"][-3:])
               if S["findings"] else "not enough candidates are eligible with validated steps")
        tr.event("recovery", f"{why}; assessing the next {len(nxt)} preliminary-eligible candidate(s)", parent=parent,
                 output={"next": [r.candidate_id for r in nxt], "validated_eligible": validated_ok()})
        if not _extract_batch(res, recs, cands, bodies, req, snap, prof, factory, nxt, tr, parent, run_dir,
                              f"round {rnd}: recovery, next {len(nxt)} candidates", t_start, progress):
            break


def _extract_batch(res, recs, cands, bodies, req, snap, prof, factory, pick, tr, parent, run_dir, label, t_start,
                   progress=None) -> bool:
    """Recipe IR extraction on `pick`, in parallel. Returns False when the model budget stopped every call."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from . import model_budget
    S = res.semantic
    pending = {r.candidate_id for r in pick}
    _emit(res, recs, cands, "validating", t_start, progress, pending)
    node = tr.event("semantic_shortlist", f"Recipe IR extraction ({label}): {len(pick)} of {len(cands)} candidates; "
                    "the rest keep the cue pre-screen", parent=parent, output={"picked": [r.candidate_id for r in pick]})
    t_all = time.perf_counter()

    def one(r):
        cid = r.candidate_id
        model_budget.check(EST_IR_USD, f"Recipe IR extraction of '{r.title[:40]}'")
        interp = factory(run_dir / "cache" / "llm" if run_dir else None)
        url, body, ctype = bodies[cid]
        t0 = time.perf_counter()
        try:
            cand2 = build_candidate(url, body, content_type=ctype, interpreter=interp, found_by=cands[cid].found_by)
            err = None
        except Exception as e:                       # a failed extraction is a result; the pre-screen stays
            cand2, err = None, f"{type(e).__name__}: {str(e)[:200]}"
        tot = {**interp.meter.totals(), "model": interp.model}
        model_budget.record("recipe_ir", tot.get("cost_usd"), model=interp.model, candidate=cid,
                            latency_s=round(time.perf_counter() - t0, 1), error=err)
        return cid, cand2, err, tot, round(time.perf_counter() - t0, 1)

    ran = 0
    with ThreadPoolExecutor(max_workers=max(1, len(pick))) as ex:
        futs = {ex.submit(one, r): r.candidate_id for r in pick}
        for f in as_completed(futs):                 # each result is shown as soon as it arrives
            pending.discard(futs[f])
            try:
                cid, cand2, err, tot, lat = f.result()
            except model_budget.BudgetExceeded as e:
                tr.event("model_call", f"skipped: {e}", parent=node, error=str(e))
                S["calls"].append({"error": str(e)})
                _emit(res, recs, cands, "validating", t_start, progress, pending)
                continue
            ran += 1
            before = recs[cid].label
            if cand2 is not None:
                cand2.found_via = cands[cid].found_via
                cands[cid] = cand2
                recs[cid] = evaluate_with_variants(cand2, req, snap, prof)
                if cand2.ir_status == "valid":
                    S["extracted"].append(cid)
            after = recs[cid].label
            ok = cand2 is not None and cand2.ir_status == "valid"
            call = {"candidate": cid, "title": cands[cid].title, "model": tot.get("model") or getattr(factory, "model", None),
                    "cost_usd": tot.get("cost_usd"), "latency_s": lat, "calls": tot.get("calls"),
                    "ir_status": cands[cid].ir_status, "label_before": before, "label_after": after, "error": err,
                    "finished_at_s": round(time.perf_counter() - t_start, 1)}
            S["calls"].append(call)
            if not ok or LABEL_ORDER.index(after) > LABEL_ORDER.index(before):
                reason = (f"Recipe IR {cands[cid].ir_status or err}" if not ok else
                          "; ".join(b.explanation for b in recs[cid].blockers[:2]) or after)
                S["findings"].append({"candidate": cid, "title": cands[cid].title, "label_before": before,
                                      "label_after": after, "ir_status": cands[cid].ir_status, "reason": reason[:240]})
            tr.event("model_call", f"Recipe IR '{cands[cid].title[:50]}': {cands[cid].ir_status or err}; "
                     f"${tot.get('cost_usd') or 0:.4f}, {lat} s; label {before} -> {after}", parent=node,
                     candidate_id=cid, cost_usd=tot.get("cost_usd"), output=call)
            res.timing["validation_complete_s"] = call["finished_at_s"]
            _emit(res, recs, cands, "validating", t_start, progress, pending)
    wall = round(time.perf_counter() - t_all, 1)
    S["batches"].append({"label": label, "picked": [r.candidate_id for r in pick], "wall_s": wall})
    S["cost_usd"] = round(sum(c.get("cost_usd") or 0 for c in S["calls"]), 5)
    S["wall_s"] = round(S["wall_s"] + wall, 1)
    return ran > 0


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
    res.next_steps = [f"[kitchen conflict] {q.question}" for q in req.clarifications if q.id.startswith("k:")] + res.next_steps
    res.outcomes, res.why = summarize_outcomes(ranked, res.retrieval, res.status)
    tr.event("rank", f"{len(eligible)} eligible shown, {len(conditional)} conditional, {len(excluded)} excluded; stop: {res.stop_reason}",
             parent=root, output={"shortlist": res.shortlist, "conditional": res.conditional, "excluded": res.excluded,
                                  "status": res.status},
             constraint_ids=[c.id for c in req.hard()])


def summarize_outcomes(ranked: list[Recommendation], retrieval: dict, status: str) -> tuple[dict, str]:
    o = {k: 0 for k in ("feasible", "confirmed_infeasible", "unresolved", "extraction_failure")}
    for r in ranked:
        o[r.outcome] += 1
    o["extraction_failure"] += len(retrieval.get("extraction_crashes", []))
    o["retrieval_failure"] = len(retrieval.get("fetch_failures", [])) + len(retrieval.get("search_errors", []))
    if o["feasible"]:
        why = f"{o['feasible']} recipe(s) pass every modeled constraint"
    elif not ranked:
        why = ("retrieval failure: " + ("search errors" if retrieval.get("search_errors") else
                                        f"{len(retrieval.get('fetch_failures', []))} page(s) could not be fetched"
                                        if retrieval.get("fetch_failures") else "searches returned nothing")
               ) if (o["retrieval_failure"] or retrieval.get("empty_searches")) else "no candidate recipes"
    else:
        parts = [f"{o[k]} {k.replace('_', ' ')}" for k in ("confirmed_infeasible", "unresolved", "extraction_failure",
                                                            "retrieval_failure") if o[k]]
        main = max(("confirmed_infeasible", "unresolved", "extraction_failure", "retrieval_failure"), key=lambda k: o[k])
        why = f"nothing feasible; mostly {main.replace('_', ' ')} ({', '.join(parts)})"
    return o, why


def recheck_candidates(parent: dict, req: MealRequest, snap: KitchenSnapshot, prof: CapabilityProfile, *,
                       run_dir: Path, run_id: str) -> tuple[RunResult, Tracer]:
    """Re-run the normal checks on a saved run's candidates (no new search or fetch) against new inputs: an edited
    kitchen, another profile, or a test scenario. Same evaluate() and ranking as the search loop."""
    t_start = time.perf_counter()
    req = _with_kitchen_notes(req, snap)
    budget = Budget(**{k: v for k, v in parent.get("budget", {}).items() if k in Budget.__dataclass_fields__})
    tr = Tracer(run_id, run_dir / "trace.jsonl")
    res = RunResult(run_id, parent["strategy"], "partial", "", dump(req), dump(snap), dump(prof), asdict(budget),
                    started_at=now_iso(), providers={**parent.get("providers", {}), "recheck_of": parent["run_id"]},
                    parent_run=parent["run_id"])
    if parent.get("retrieval"):                     # the parent's retrieval failures still explain missing pages
        res.retrieval = parent["retrieval"]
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


def _with_kitchen_notes(req: MealRequest, snap: KitchenSnapshot) -> MealRequest:
    """Attach request-vs-kitchen conflict notes (non-blocking) for THIS kitchen; earlier kitchens' notes are replaced."""
    notes = equipment_conflicts(req, snap)
    keep = [q for q in req.clarifications if not q.id.startswith("k:")]
    return req.model_copy(update={"clarifications": keep + notes})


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
