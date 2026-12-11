# Recipe agent: architecture walkthrough (code as of 2026-12-06)

This describes the uncommitted working tree on branch `recipe-agent` (checkpoint `ae2a926` plus 22 modified and
about 20 new files). It was written from the code and from one recorded run. No code was changed and no new run was
made to produce it. File paths are relative to `recipe_planning/`.

## 1. One request, end to end: "spicy noodles, I'm allergic to shellfish"

- **Run:** `runs/ui/20261205_231320_7645_catalog_loop` (Jack, browser `/app`, 2026-12-05 23:13).
- **Settings:** local catalog mode, kitchen `home_v1`, profile `home_cook`.
- **Server:** the one restarted at 23:10 with the in-loop Recipe IR code.

| # | Stage | Input → output | Code | Kind | Repeats / blocks / asks / stops when | When |
|---|---|---|---|---|---|---|
| 1 | Browser submit | text, kitchen, profile, mode, and a budget the PAGE picks per mode → `POST /api/run` | `static/app.html` `start()` | deterministic | — | before results |
| 2 | Start job | body → `{job, run_id}`; writes request/snapshot/profile/meta.json; runs the agent in a background thread | `server.py` `start_run` | deterministic | parse failure raises → error shown | before results |
| 3 | Parse the request | turns → `MealRequest` + `parse_info` | `parsing.py` `parse_conversation` → `request_llm_explore.ExploreModelParser.parse_turns` → `validate` → `floor` (the floor reruns the rules: `request.parse_request` / `update_request`) | **LLM** (Haiku 5.5 via OpenRouter, prompt explore-v2) + deterministic validation and rule floor | model budget refuses → error. A **hard** unsupported requirement or a contradiction → a **blocking question** (step 5) | before results |
| 4 | Load inputs | kitchen JSON → `KitchenSnapshot`; profile YAML → `CapabilityProfile`; kitchen-conflict notes (`k:` questions, non-blocking) | `snapshot.load_snapshot`, `capability.load_profile`, `agent._with_kitchen_notes` | deterministic | — | before results |
| 5 | Blocking gate | any blocking clarification → status `needs_clarification`, no search | `agent.run_agent` | deterministic | **asks** and **stops** (L07 "one pot", L12 "not spicy") | before results |
| 6 | Plan queries | request → up to 2 queries (terms, `-exclusions`) | `agent.QueryPlanner.initial` | deterministic | — | before results |
| 7 | Search | query → ranked URLs | catalog: `catalog.CatalogSearch` (BM25 over 900 stored JSON-LD recipes); live: `web.BraveSearch` (default) / SerpApi / DDG; fixture: `web.FixtureSearch` | **cached local index** / **search API** / fixture | an empty result counts as no progress | before results |
| 8 | Fetch | URL → page body; skips video sites; expands roundup pages into ≤4 recipe links | `agent.run_agent` loop, `pages.classify`, `pages.roundup_links`; `CatalogFetcher` / `LiveFetcher` + `Recorder` / `FixtureFetcher` | catalog/fixture: local; live: HTTP | per-round fetch share = ceil(max_fetches / rounds); **wall-time check before every fetch** | before results |
| 9 | Ingest | page → `RecipeCandidate`: JSON-LD or HTML fallback, parsed ingredient quantities, sentence-level **cue pre-screen** of steps (operations from `rules/operation_map.yaml`) | `extract.build_candidate`, `capability.cue_operations` | deterministic | crash → recorded as an extraction crash, run continues | before results |
| 10 | Check | candidate × request × kitchen × profile → `Recommendation` (label, 6 dimensions, blockers, preference fit) | `checks.evaluate_with_variants` → `checks.evaluate` → `_finish` | deterministic (diet rules, densities, equipment, operation maps) | — | before results |
| 11 | Preliminary cards | current ranking → `/api/job` `partial` → page cards marked "preliminary" | `agent._emit`, `server.job_status`, `app.html renderPartial` | deterministic | — | **during browsing** (here at 0.2 s) |
| 12 | Recipe IR (in each round) | top 3 readable, non-excluded candidates (round 1); then preliminary-**eligible** ones while fewer than `max_results` are validated | `agent._ir_round` → `_extract_batch` → `extract.build_candidate(interpreter=llm.Interpreter)` → `recipe_ir.api.interpret` → `recipe_pipeline.run_pipeline` (extract → validate → one retry → one guarded repair) | **LLM** (Haiku 5.5), parallel threads | each call budget-checked (`model_budget`); cap `Budget.max_ir` = 9; disqualifications become `findings` | **during browsing**; it **blocks the next round** |
| 13 | Stop or revise | stop if enough IR-validated eligible results, fetch budget, cost, no progress, last round, or wall time; else revise queries from the blockers (now including IR findings) | `agent.run_agent`, `QueryPlanner.revise` | deterministic | **repeats** up to `max_rounds` | during browsing |
| 14 | Final ranking | ranking, labels, shortlist, conditional list, next steps, outcome summary → `result.json` | `agent.finalize`, `agent._rank`, `checks.classify` | deterministic | — | end of run |
| 15 | Final cards | `result.json` → cards; a badge reads "Fits (preliminary)" when a candidate has no IR | `app.html render()` / `card()` | deterministic | "Look at more recipes" doubles the fetch budget (a new run); changing kitchen/profile → `/api/recheck` (no search) | end of run |
| 16 | Selection | `{run_id, candidate_id, snapshot, profile}` → `PlanningHandoff` (`handoff_<cid>.json`) | `server.do_select` → `handoff.build_handoff` | deterministic recheck; **LLM only if** the candidate has no IR (extracted from the cached page) | blocked unless the label is eligible, there is no dependency cycle, no unsupported step, **and Recipe IR is valid** | **only after selection**. Only the trace view `/` has a select button; `/app` has none |

### What the request became
- **Hard:** `diet shellfish_free` (scope "me").
- **Soft:** `dish noodles`, plus an unchecked soft wish `spicy`.
- **No corrections:** neither validation nor the floor changed anything.

### Timeline (run start = 0)

| t | Event | Calls / cost |
|---|---|---|
| 0.0 s (before start) | request parse | 1 LLM call, 1.48 s, 1315 + 278 tokens, $0.00027 |
| 0.0 | round 1: `noodles spicy -shellfish`, `noodles -shellfish` | 2 catalog searches, 18 hits each, about 1 ms |
| 0.0–0.2 | 6 fetches + ingest + checks (fetch share for round 1 = ceil(18/3) = 6) | local, 17–26 ms checks each |
| 0.2 | preliminary cards (`first_results_s` 0.2) | — |
| 0.2 | Recipe IR on the top 3: ramen, tantanmen, udon (in parallel) | — |
| 34.7 | IR ramen: valid, 1 call | $0.0051 |
| 86.1 | IR udon: valid, **2 calls**, 85.8 s | $0.0141 |
| 195.5 | IR tantanmen: **extraction_errors**, 2 calls, 195.3 s | $0.0281 |
| 195.5 | diagnose → round 2: 2 revised queries (`-mentsuyu -katsuobushi`, `soy sauce -mentsuyu -mirin`) | 2 catalog searches |
| 195.5 | first round-2 fetch refused: elapsed 195 s > `max_wall_s` 120 → **stop: wall-time budget** | 0 fetches |

**Totals:**
- 4 searches, 6 fetches, 6 candidates.
- 0 eligible; 5 "can't confirm"; 1 excluded (Soba Noodle Soup: dashi, which is a fish broth, fails shellfish_free).
- Model cost $0.0475 ($0.00027 parse + $0.0473 IR). Wall time 195.5 s.

### The udon recommendation and its 85.8 s Recipe IR call

**Why it was extracted at all.** Round 1 IR takes the top 3 readable, non-excluded candidates by `_rank`, whatever
their label. All five non-excluded candidates were "needs_clarification". Udon ranked 3rd, so it was picked.
- **Ranking quirk:** udon is scored as **missing** "dish: noodles". The dish check is a word-boundary match, and
  "noodles" does not match "Noodle" in "Easy Udon Noodle Soup".
- **This is the new behavior:** before the in-loop change, IR ran once after all rounds. Jack's earlier run of the
  same request (`…230751_ae79…`, 18 candidates) was in that step when I restarted the server at 23:10, so it never
  finished.

**Why 85.8 s.** It was two sequential model calls inside `recipe_ir.recipe_pipeline.run_pipeline`, replayed offline
from the recorded responses in `cache/llm/0df15fb288c94f5d_{0,1}.json`:
1. **Extraction:** 16 steps, status `extraction_errors`, with 2 errors (`unknown_input udon_with_satsumaage`,
   `unknown_input bowl_with_kamaboko`): two steps used intermediate items no earlier step produced.
2. **Guarded repair:** "accepted: extraction errors 2 → 0", 16 steps, valid, 16 dependency edges.

The recorded files do not split the latency between the two calls; only the 85.8 s total is stored. One
call took 34.5 s for the ramen recipe, so two calls of this size are consistent. The source given to IR was the
catalog's stored JSON-LD text (1,961 chars), not the full page.

**What it contributed.**
- **Steps:** the cue pre-screen's 21 sentence "steps" (2 of them "instruction not interpretable") became 16 grounded
  steps, each one operation, with dependency edges.
- **Blockers:** the capability dimension went from unknown to pass, removing 2 unknown blockers.
- **Label:** unchanged, needs_clarification → needs_clarification. The remaining blockers are not about steps:
  - "mentsuyu" is not in the reviewed food list, so shellfish_free cannot be verified (dietary unknown);
  - mentsuyu and udon noodles are not in the kitchen, and the egg must be boiled (inventory fail);
  - spinach 0.5 head vs 300 g has no stated conversion (inventory unknown).
- **Outcome:** it did not change the outcome or the ranking. It would matter only if this recipe were selected: the
  handoff could then be eligible on steps, but the dietary and inventory blockers still block it.
- **Cost:** $0.0141 and 85.8 s. It did not set the run's wall time: the three calls ran in parallel, and the 195 s
  tantanmen call (which then failed) did. That wait used up the wall budget, so round 2 searched but fetched nothing.

## 2. Source modes

| | Local catalog (`catalog`) | Fixture (`fixture`) | Live search (`live`) | Supplied URLs (`urls`) |
|---|---|---|---|---|
| Search | BM25 over `catalog/entries.jsonl` (900 real recipes, JSON-LD only, built from sitemaps by `catalog build`) | `fixtures/web/search_index.yaml` | Brave by default (`RECIPE_SEARCH_PROVIDER`; SerpApi or DuckDuckGo only when chosen; a missing key raises, no fallback) | the URL list (`urls.txt` or from the page) |
| Fetch | the stored JSON-LD wrapped as a page (`catalog.page_for`) | 22 synthetic `.test` pages (`fixtures/web/pages.yaml`) | HTTP (`LiveFetcher`); pages cached under the run's `cache/pages` | HTTP |
| Network | none for search or fetch; the LLM parse and IR still call OpenRouter | none (and the parser defaults to rules) | Brave plus page hosts plus OpenRouter | page hosts plus OpenRouter |
| Default parser | model | **rules** | model | model |
| Default Recipe IR | shortlist on | **off** | shortlist on | shortlist on |
| Budget sent by `/app` | 3 rounds, 18 fetches, 6 results, 18 per query, 120 s | `{}` → `Budget()` defaults (3 rounds, 12 fetches, 3 results, 180 s) | 2 rounds, 18 fetches, 4 results, 10 per query, 150 s | (not offered in `/app`) |
| Shown in | `/app` (first option, and the default unless the browser remembers another) and `/` | both | both | `/` only |

Other active defaults:
- **Parser and spend:** `RECIPE_PARSER` = model; spend cap `RECIPE_MODEL_BUDGET_USD` = 5.00 (ledger
  `runs/model_spend.jsonl`, about $0.47 spent).
- **Models:** IR model `openrouter:anthropic/claude-haiku-5.5` (`server.IR_MODEL`); shortlist k = 3;
  `Budget.max_ir` = 9.
- **UI defaults:** kitchen `home_v1`, profile `home_cook`.

## 3. Implemented vs proposed

**Implemented and exercised live:**
- the model parser with validation and the floor rules;
- Brave search;
- Recipe IR inside the loop with recovery;
- the IR gate on the handoff;
- progressive cards;
- kitchen unit facts;
- timing fields.

**Implemented but tested offline only:** the recovery path (next candidates after IR disqualifies the shortlist),
tested with a forced-failure fake extractor. No live run has hit it yet: the omelet and noodle runs had no
preliminary-eligible candidates.

**Proposed, not implemented:**
- don't block search on an uncheckable hard requirement (L07/L12);
- overlap IR with the next round's search;
- bound IR by the wall-time budget;
- match kitchen names that contain state words ("frozen peas");
- the closed-world diet list policy (`eval/POLICY_PROPOSAL_known_foods.md`);
- the formal 24-case parser experiment (no `FREEZE.json`; needs Jack's review);
- a select button in `/app`.

## 4. Supporting components

| Component | Where | Notes |
|---|---|---|
| UI: user view | `static/app.html` (`/app`) | cards, progressive updates, recheck on kitchen/profile change, save as a regression case; **no selection** |
| UI: trace view | `static/index.html` (`/`) | every event, scenario tools, selection and handoff, all modes including urls; extractor choice: cue / gold replay / **per-page LLM** |
| UI: parser review | `static/review.html` (`/review`) | only Jack's clicks record reviews |
| Kitchens | `fixtures/kitchens/*.json` (7 + `two_snapshots/`) | hand-written stand-ins for perception; `unit_facts` and `quantity_assumption` are optional |
| Capability profiles | `skills/{home_cook,chefbot_sim,chefbot_real}.yaml` → `capability.py` | operation-level can / can't / assist |
| Rules | `rules/diet_rules.yaml`, `densities.yaml`, `equipment.yaml`, `operation_map.yaml` | Claude drafts, awaiting Jack's review |
| Checks | `checks.py` (evaluate, variants, labels, kitchen conflicts), `quantities.py` | all deterministic |
| Handoff | `handoff.py` | rechecks against the inputs in force; IR gate; compiles a ChefBot job from the IR |
| Scenarios | `scenario.py`, `/api/scenario` | simulated "assume" kitchens/profiles, always labeled SIMULATED |
| Traces | `trace.py` → `runs/ui/<run>/trace.jsonl` | one event per stage, with parent ids, latency, cost and evidence |
| Caches | `runs/<…>/cache/{searches.json,pages/,llm/,parse/}` via `web.Recorder` / `llm.Interpreter(record_dir)` | replayable (`ReplaySearch`, `ReplayFetcher`, `RecordedInterpreter`); `runs/` is 1.4 GB and git-ignored |
| Spend ledger | `model_budget.py` → `runs/model_spend.jsonl` | check before each call, record after |
| Evaluations | `evaluate.py` + `eval/scenarios.yaml`, `eval/heldout.yaml` (fixture); `cases.py` + `eval/manual_cases`; `realsource.py` + `eval/real_source`; `parser_eval.py` + `eval/parser_cases` (formal, frozen-pending); `explore.py` + `eval/exploratory/*` (exploratory suites, live sets, replay scorers, demos) | `eval/SETS.md` lists which sets are spent |
| CLI | `__main__.py`: run, select, serve, eval, report, real-source, cases, parser-eval, catalog, explore, export-profile | `run` uses the **rule parser and no shortlist**: not the app path |

### Duplicated or experimental paths
1. **Two request parsers in the app path.** Rules (`request.py`) and model (`request_llm_explore.py`, exploratory
   prompt). The "formal" `request_llm.py` prompt is kept frozen for the 24-case experiment and isn't used by the app.
2. **Two ways to run Recipe IR.** Per page (`run_agent(interpreter=…)`, the trace view's "LLM" extractor and the
   CLI) and the shortlist (`shortlist_extractor`, the `/app` default). Selecting a candidate can add a third,
   one-off IR call (`do_select`).
3. **Two UIs with different capabilities.** Selection, scenarios and urls mode exist only in `/`.
4. **Two selection paths.** `server.do_select` (extracts IR if missing) and `__main__ select` (doesn't).
5. **Several ways to drive a request through the pipeline.** `run_agent` is called from the server,
   `eval/exploratory/demo_pipeline.py`, `explore.py` live mode, `cases.py` and `evaluate.py`, each with its own
   budgets. `demo_pipeline.py`'s selection rule (the best candidate WITH IR) is not the app's (the user picks).
6. **Several label orderings.** `checks.LABEL_ORDER`, `agent._rank`'s use of it, and `app.html`'s own `ORDER` and
   `LABEL` tables.
7. **Experimental:** `extract_repeats.py`, `explore.py`, `eval/exploratory/*`, `two_snapshots.py`, `scenario.py`,
   the catalog builder.

## 5. Current flow

```
 /app (browser) ── POST /api/run ──► server.start_run ──► thread: agent.run_agent
                                        │
   parse_conversation: LLM parse ─► validate ─► rule floor            [before results]
        │ blocking question? ── yes ─► needs_clarification (no search) ─► cards: question
        ▼
   ┌─ round r (≤ max_rounds) ─────────────────────────────────────────────┐
   │ QueryPlanner.initial / revise ─► search (catalog BM25 | Brave | fixture)
   │ ─► fetch (≤ share; wall-time check per fetch; roundups expanded)      │
   │ ─► build_candidate (JSON-LD/HTML + cue pre-screen) ─► checks.evaluate │
   │ ─► _emit "preliminary" ──► /api/job partial ──► preliminary cards     │ [during browsing]
   │ ─► _ir_round: Recipe IR (LLM, parallel, budget-checked, ≤ max_ir)     │
   │        └ recheck; findings; next preliminary-eligible if needed      │
   │ ─► stop? (enough IR-validated eligible | fetch | cost | wall | none)  │
   └──────── no ─► revise from blockers + IR findings ──────────────────────┘
        ▼
   finalize ─► result.json + trace.jsonl ─► final cards ("Fits (preliminary)" if no IR)
        ▼  (trace view only)
   POST /api/select ─► do_select [IR now if missing] ─► build_handoff (recheck vs current
   kitchen/profile; eligible only if label eligible, no cycle, no unsupported step, IR valid)  [after selection]
```

## 6. Unresolved design choices
1. **Wall-time budget vs Recipe IR.** IR is not bounded by `max_wall_s`, and IR inside the loop can consume the
   whole budget, so later rounds fetch nothing (this run: 6 candidates instead of the earlier run's 18). Choices:
   bound IR by time, overlap it with the next round, or move it back after the search.
2. **Which candidates get IR.** Top 3 by rank regardless of label, versus only plausible ones (e.g. skip a recipe
   whose dietary or inventory blockers already decide the outcome, as with udon).
3. **Uncheckable hard requirements.** Block before searching (current: L07, L12), versus search and ask afterwards.
4. **Selection in `/app`.** Add it, or keep the handoff a trace-view action.
5. **The closed-world diet list.** Unknown foods (mentsuyu) make most real recipes "can't confirm".
6. **Unit facts and kitchen naming.** Who supplies size/density facts; how state words in names are matched.
7. **Dish matching.** Singular vs plural in titles (the udon "missed noodles" quirk).
8. **One parser path.** Converge the exploratory model prompt and the formal one, and decide the rule floor's
   long-term role.
9. **D02 expectation.** My case says nut-free, which contradicts Jack's peanut rule; waiting for his decision.
