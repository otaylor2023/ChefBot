# ChefBot recipe agent

A meal request plus a kitchen snapshot go in. The agent discovers recipes on the web, extracts their requirements,
checks them against explicit constraints, and returns ranked options backed by evidence, or an honest "nothing
qualifies, and here is why". Selecting an option produces a validated planning handoff. **Nothing here runs the robot**:
no module imports `chefbot/`, and a test enforces that.

Spec: [`../AGENT_PLAN.md`](../AGENT_PLAN.md), the final-project plan of 2026-12-05. Results: [`../eval/EVAL_REPORT.md`](../eval/EVAL_REPORT.md).

```text
request text ──parse──> MealRequest (hard/soft constraints, guests, servings, assumptions, blocking questions)
kitchen JSON ─────────> KitchenSnapshot (amounts, states, label facts, equipment, staples)   profile ──> CapabilityProfile
        │
        ▼   loop (≤ rounds / fetches / wall time / cost)
  plan queries ──search──> URLs ──dedupe, bounded fetch──> page ──extract──> RecipeCandidate
        ▲                                                  (JSON-LD/text; optional recipe_ir.interpret)
        │                                                           │
  revise query <── diagnose blockers <── checks: request · dietary · inventory · equipment · capability (pass/fail/unknown)
        │
        ▼
  rank (label first, then preferences) ──> shortlist · conditional · excluded · next steps
        │ select
        ▼
  recheck vs latest snapshot ──> PlanningHandoff (steps + dependencies + provenance; job via recipe_ir.to_job when IR exists)
  every operation ──> TraceEvent (JSONL)
```

## Run it (from `recipe_planning/`)

```bash
python3 -m venv ~/.venvs/recipe_agent && ~/.venvs/recipe_agent/bin/pip install "openai>=1.66" "pydantic>=2.7,<3" pyyaml pytest
PY=~/.venvs/recipe_agent/bin/python

$PY -m pytest tests -q                                      # 114 offline tests
$PY -m recipe_agent run --request "I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two." \
    --snapshot fixtures/kitchens/home_v1.json --out runs/demo   # offline fixture web
$PY -m recipe_agent select runs/demo <candidate_id> --snapshot fixtures/kitchens/home_v2.json   # recheck + handoff
$PY -m recipe_agent report runs/demo                        # static replay page, labeled REPLAY
$PY -m recipe_agent serve                                   # UI at http://127.0.0.1:8765
$PY -m recipe_agent eval                                    # 40 dev scenarios; --scenarios eval/heldout.yaml for held-out
$PY -m recipe_agent run --mode live --urls urls.txt --request "..." --snapshot ...   # real pages, your URL list
$PY -m recipe_agent run --mode replay --replay runs/<live run> --request "..." --snapshot ...   # exact replay
```

Options: `--strategy one_pass` (the baseline), `--rounds/--fetches/--results` (budget), `--followup "Actually, make
that four servings"`, `--profile chefbot_real|chefbot_sim|home_cook`, `--gold-replay` (recorded human extractions),
`--llm MODEL` (the existing recipe_ir extractor; needs `OPENAI_API_KEY` or `OPENROUTER_API_KEY`).

## Modules

| file | role |
|---|---|
| `contracts.py` | MealRequest, KitchenSnapshot, CapabilityProfile, RecipeCandidate, ConstraintResult, Recommendation, PlanningHandoff, TraceEvent |
| `request.py` | deterministic parser: force (must/prefer), guest scope, servings, exclusions, time, equipment, conflicts and unmodeled diets as blocking questions. `update_request` applies corrections without dropping anything; an LLM parser can only add to it (`merge_parsed`) |
| `quantities.py` | amounts/units. Converts only within a family, or through the reviewed `rules/densities.yaml` for listed names; servings scaling |
| `capability.py` | loads `../skills/*.yaml`; `profile_from_agent_config` exports a read-only profile from an agent.yaml through `rules/operation_map.yaml`; per-sentence operation cues |
| `extract.py` | page → candidate: verbatim ingredient lines, preparation, cooked-state needs, equipment, steps, yield, time; flags embedded instructions; optional `recipe_ir.api.interpret` via `llm.py` |
| `checks.py` | per-dimension verdicts with evidence, every blocker, label derivation, explicit optional-ingredient variants |
| `agent.py` | the bounded loop (`loop` / `one_pass`), evidence-driven query revision, ranking, next steps |
| `handoff.py` | selection recheck, dependency graph (IR edges or source order, stated), cycle check, `compile_job(include_unsupported=True)` |
| `web.py` | search/fetch providers: fixture, record/replay, live fetch (http(s) only, public IPs, ≤3 redirects, ≤2 MB, timeout), DuckDuckGo/Brave/URL-list search |
| `trace.py`, `report.py`, `server.py` + `static/index.html`, `evaluate.py` | trace JSONL, replay page, local UI, evaluation |

Data: `rules/diet_rules.yaml` (fixture rule set, **draft for review**), `rules/equipment.yaml`, `rules/operation_map.yaml`,
`rules/densities.yaml`; `../skills/home_cook.yaml`, `chefbot_sim.yaml`, `chefbot_real.yaml` (exported from the real_kitchen
agent.yaml); `../fixtures/kitchens/*.json`; `../fixtures/web/` (a synthetic `.test` mini-web, generated by
`build_fixtures.py`); `../eval/scenarios.yaml` (40 dev) and `heldout.yaml` (10).

## Labels and verdicts

Each candidate has a verdict per dimension: request, dietary, inventory, equipment, capability, extraction. Each one is
`pass | fail | unknown`. The label is derived from them, and every blocker is kept:
`excluded` (a hard constraint fails) > `needs_clarification` (a hard fact is unknown) > `needs_assistance` (capability
or equipment) > `missing_ingredients` > `eligible`. Preferences only rank results within a label. The UI says
"passes modeled constraints", never "safe".

## UI, scenario testing and regression cases

`python -m recipe_agent serve` → http://127.0.0.1:8765. API keys are read from the nearest `.env` (never shown).
- **Sources:** fixture web (offline) · **supplied-URL mode** (only the URLs you list; no web search) · web search
  (Brave with `BRAVE_API_KEY`; keyless DuckDuckGo is currently blocked). Runs go to the background; the page polls.
- **Extraction:** cue pre-screen, recorded human extractions, or a real model (`openrouter:anthropic/claude-haiku-5.5`).
  Model responses are recorded under `runs/ui/<run>/cache/llm/`, so a replay needs no model and no key.
- **Scenario testing** (purple panel): assume all skills / all equipment / sufficient quantities; deliberate scenarios
  around one recipe (fully stocked, one missing, insufficient quantity, missing equipment, unsupported skill) with a
  seed; seeded random kitchens; reset. Each builds an explicit simulated snapshot (`scenario` field, id `+scenario:…`)
  or an assumed profile (`…+ASSUMED-skills`, environment `simulation`) and re-runs the normal checks on the run's
  recipes. Verdicts, request constraints and diet rules are never touched. Assumptions show beside the results and are
  kept in `result.json`, the trace (`scenario` event), handoffs and the replay page.
- **Selection** always rechecks against the inputs in force *now* (edited kitchen or scenario). Content fingerprints
  catch an edit that keeps the same `id@version`; the handoff records `stale_snapshot` / `profile_changed`.
- **Regression cases:** "Save this run as a regression case…" → `eval/manual_cases/<id>/` (question, kitchen,
  profile, assumptions, source recording incl. model responses, actual result, your expected behaviour). Failing cases
  are kept. Replay offline: `python -m recipe_agent cases`. These are separate from `eval/scenarios.yaml` / `heldout.yaml`.

## What is verified, and what is not (2026-12-05, after the real-model + browser session)

- **Real model, ran:** `openrouter:anthropic/claude-haiku-5.5` (served by "Claude Platform on AWS"). Smoke test:
  2 calls, 42 s, $0.0072. CLI supplied-URL run: 3 fetches, 4 calls, 157 s, $0.027. Browser-started run: 3 fetches
  (1 HTTP 403), 2 calls, 112 s, $0.016. Costs are OpenRouter's reported figures.
- **Fixed because of those runs:** the provider-grammar fallback never fired through OpenRouter (every call failed
  with HTTP 400); "under an hour" was not parsed; an unlisted ingredient (katsuobushi, fish flakes) silently PASSED a
  hard vegetarian check. The diet checker is now closed-world: an ingredient not in the reviewed food list is
  `unknown` (rules `fixture-2`).
- **Browser, exercised by Claude in Chrome:** fixture run, deliberate scenarios (one missing, unsupported skill),
  all-skills assumption with `chefbot_real`, seeded random kitchen (identical twice), reset, a same-id kitchen edit →
  stale banner → selection BLOCKED, the handoff and trace tabs, and saving a passing and a failing case (both replay
  offline with no key).
- **Still not working / not run:** live web search (no `BRAVE_API_KEY`); OpenAI path (no key); model *request*
  parsing (interface only); repeated model runs (variance); phone-width layout not checked in a real narrow window.
- **Known imprecision:** diet terms are matched in the whole ingredient line, including usage notes ("miso (use 1
  Tbsp per cup of dashi)" → unknown). It errs toward asking, never toward passing.
- The diet rules (incl. the new `known_foods` list), density table, operation map and labels remain drafts for review.

### Added after checkpoint commit `ae2a926` (local, not pushed)
- **Real-source eval** (`eval/real_source/`, `python -m recipe_agent real-source fetch|show|eval`): 29 labeled cases on
  23 real pages (unfamiliar, compatible, conflict, missing-info). Labels written by Claude before the checker ran;
  **none reviewed by Jack yet**. First (independent) run: 16 correct, 2 unknown-correct, **3 false passes** (R03 GF
  swap in a note, R07 "Cinnamon Sweet Bits" read as cinnamon, R26 "meats" plural), **1 false rejection** (R05 ham in a
  note), 6 over-cautious unknowns, 1 retrieval failure (403). Those four are fixed and moved to `eval/regression.yaml`;
  the post-fix numbers are not an independent measure. See `eval/SETS.md` for which sets are spent.
- **Outcome taxonomy** in the UI, results and eval: feasible / confirmed infeasible / unresolved / extraction failure
  per candidate, plus run-level retrieval failures (search errors, empty searches, fetch failures).
- **Human profile interpretability:** a step the profile has no operation for passes for a person only if it reads as
  an instruction (`capability.interpretable`); gibberish, hostile text and "see the video" stay `unknown` (tested).
- Proposed, not run: `eval/PROPOSAL_parser_and_repeats.md` (≈ $0.26–0.36, cap $1). Jack's guide: `UI_TESTING.md`.

### Added later on 2026-12-05 (uncommitted)
- **User view** `/app` (photos, links, plain-language badges, refine, save case) beside the trace view `/`; parser-case
  review page `/review` (only Jack's click records a review).
- **Local recipe catalog** (`catalog.py`, `python -m recipe_agent catalog build|stats`): seeded sample of sitemap posts
  from 6 recipe sites, robots.txt respected, ~1 request/s; only pages with Recipe JSON-LD kept; stored git-ignored in
  `catalog/`. Catalog runs are offline and take about a second.
- **Model request parser** `request_llm.py` (not yet called: pending approval) and `MealRequest.unsupported`;
  `parser_eval.py` scoring, freeze and run guards; `extract_repeats.py` repeat-extraction measures. All tested offline.
- **Normalization fixes** (regression tests in `tests/test_normalization.py`), kept apart from diet policy; policy
  coverage gaps measured on the catalog in `eval/POLICY_PROPOSAL_known_foods.md` (not applied).
