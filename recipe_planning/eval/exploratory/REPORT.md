# Exploratory suite: report (2026-12-05)

EXPLORATORY, not the formal benchmark. Every expectation in `cases_v1.yaml`, `fresh_v1.yaml` and `fresh_v2.yaml` is
**agent-authored and not reviewed by Jack**. The 24 formal parser cases (`eval/parser_cases/`) were not parsed or run.
The rule parser has changed since those 24 were written. No experiment is frozen yet (`FREEZE.json` does not exist).

## 1. What ran, and which stages used a model

| stage | run1 (83 live cases) |
|---|---|
| request understanding | rule parser (`request.py`); **no model** |
| search planning and revision | deterministic `QueryPlanner`; **no model** |
| page ingestion (structured) | schema.org JSON-LD for 832 candidates; HTML text fallback for 269 |
| semantic recipe extraction (Recipe IR interpreter, `recipe_ir/llm_extractor`) | **not called in any case**: no `cache/llm`, no `llm` metrics in any run dir; equipment and steps come from verb cues (`capability.cue_operations`) |
| checks and ranking | deterministic |

Model spend: $0.00. The model parser (`request_llm.py`) and the new exploratory variant (`request_llm_explore.py`)
were not called. No model budget is approved.

## 2. Search accounting (SerpApi free plan, 250 per month)

| run | attempted calls (recorded) | distinct new query strings | quota reading before → after | counted by provider |
|---|---|---|---|---|
| before run1 (provider verification) | | | 250 → 249 | 1 |
| run1 (83 cases; P14 crashed after 3 calls) | 258 | 154 | 249 → 95 | 154 |
| run2 + run2b (13 fresh) | 40 | 33 | 95 → 62 | 33 |
| run3 reruns (9) | 28 | 16 | 62 → 46 | 16 |
| **total** | **326** | **203** | **46 left** | **204** |

SerpApi does not count an identical query repeated within an hour, because it serves it from cache. That is why 258
attempted calls cost 154. The "255" reported earlier was attempted calls in completed rows, not provider-counted
searches. "Quota" values are free account readings taken after each case.

The application now uses **Brave** by default; see section 7.

## 3. First failure per case: mutually exclusive (run1 as run, 83 cases)

The earlier "105" summed every stage of every case. Stages are recorded in pipeline order, so the first one is the
single category for that case.

| first failure | cases | of which critical / non-critical-only |
|---|---|---|
| request understanding | 42 | 7 / 35 |
| follow-up state | 8 | 5 / 3 |
| kitchen fit (nothing within 2 missing items; was called "presentation") | 6 | |
| extraction | 4 + 1 crash | |
| ranking | 2 | |
| retrieval | 1 | |
| none detected | 19 | |
| **total** | **83** | |

Additional, later failures in 27 cases: kitchen fit 26, extraction 11, retrieval 3, ranking 1. That is 41 additional;
64 non-"none" first failures plus 41 additional gives the old 105.

## 4. Request understanding: underlying limitations

The trace runs offline (`trace_understanding.py`): parse → current query → run1 queries → re-ranking of run1's
recorded candidates. It found five limitations; individual phrases are symptoms of these.

1. **Closed vocabularies.** The parser has 14 cuisines, 15 proteins and 18 dishes. Anything else is dropped or kept
   only as an unchecked wish ("chili", "vegan steak", "sweet and sour", "nuggets").
2. **Unchecked wishes never reached ranking.** They shaped only the first query, so "spicy and crunchy" and "comfort
   food" ranked like "dinner".
3. **Ranking put kitchen fit ahead of relevance.** In 69/100 cases the best-matching recorded candidate was not first.
4. **There is no "use this equipment" slot**, only "avoid". "Slow cooker" could not be checked, and the revision step
   even excluded it.
5. **Revision mined exclusions from any blocker text** (`-"taylor farm caesar kit"`, `-"chili powder"` in a chili
   search) and replaced the dish with kitchen items ("stir fry pasta" → "spinach").

### Ten representative failures

All "expected" readings are agent-authored. **AMB** marks one of the 19 ambiguous expectations.

| id | request | expected | run1 parse | run1 query (→ revision) | fix |
|---|---|---|---|---|---|
| T05 | slow cooker chili, I'll be out all day | soft wish: slow cooker; dish chili tolerated | nothing | `dinner` → `dinner -"slow cooker"` | **done**: requested equipment kept in the query and checked against the kitchen; conflict note; dish words count in ranking |
| C01 | craving something spicy and crunchy | soft unchecked: spicy, crunchy | nothing | `dinner` | **partly**: now `spicy crunchy dinner`; title hits count as relevance; spiciness itself stays unchecked |
| C08 | sweet and sour chicken pls | soft chicken; "sweet and sour" style | soft chicken only | `chicken` → `chicken sweet onion -"garlic powder"` | now `chicken sweet and sour`; **proposed**: keep the dish phrase verbatim (open vocabulary) |
| F09 | pasta with shrimp / actually skip the shrimp, use chicken | pasta, chicken; shrimp dropped | shrimp still soft | `shrimp chicken pasta` | **done** (`chicken pasta -shrimp`); now a regression case |
| C02 | I want comfort food, it's cold out | soft comfort / warm | nothing | `dinner` | **partly**: `comfort food dinner`; **proposed**: semantic relevance (soup and stew are comfort food) needs the model parser or dish expansion |
| H03 **AMB** | I had a big pasta lunch. Dinner for two? | recent pasta; no variety wish (a soft steer is tolerated) | correct | `dinner` | a planner bug I introduced briefly ("lunch") is fixed; the remaining problem is open-request genericness |
| F02 **AMB** | chicken dinner / oh wait, my guest is vegetarian | vegetarian hard; chicken dropped or asked | chicken soft kept | `vegetarian chicken` (returned vegan "chicken" pages) | **done**: conflicting preference dropped. My label tolerated chicken, so the scorer marked run1 correct: the label was too lenient |
| D12 **AMB** | vegetarian dinner, but my son only eats chicken nuggets lol | ask: diners are incompatible | vegetarian + soft chicken (son), no question | (not live) `vegetarian chicken nuggets` | **proposed**: detect when one diner's only food conflicts with the shared diet, and ask |
| P15 **AMB** | make it with stuff I already have, no shopping trip | hard "only what I have" | invented hard exclusion "shopping trip" | `dinner -"shopping trip"` | now a hard unchecked requirement plus a question; **proposed**: map it to a real filter (inventory must pass), which the checker can verify |
| V04 **AMB** | help me decide: pasta or a stir fry? | both soft, or ask | both soft (correct) | `stir fry pasta` → `spinach` | **proposed**: one query per option; revision must never replace the dish |

## 5. Two questions on recorded candidates (no new search)

Script: `two_conditions.py`. It uses the current parser and checker; dietary rules are active in both conditions.

**A. Kitchen assumed to have everything.** Only diet, hard request constraints and readability count.

- **run1:** specific requests: 27/43 have a relevant recipe that fits. Open requests: 32/39 have a fitting recipe.
- **Fresh (13):** specific 6/6, open 5/7.

By category (run1):

| category | relevant and fits (specific) | fits (open) |
|---|---|---|
| craving | 7/9 | n/a |
| pantry | 9/10 | 3/3 |
| follow-up | 5/7 | 6/7 |
| time | 3/8 | 6/7 |
| diet | 0/1 | 4/8 |
| conflict | 0/2 | 1/2 |

Notes:
- Time cases are often unknown because pages don't state a total time.
- In diet cases most recipes stay unresolved even with the kitchen assumed: an ingredient outside the reviewed food
  list blocks under the closed-world policy.

**B. Actual kitchen** (`home_v1`, home_cook profile).

- No case has an eligible recipe.
- **Candidate outcomes:**

  | outcome | candidates |
  |---|---|
  | unresolved facts | 391 |
  | missing 3+ items or unknown amounts | 377 |
  | needs equipment or help | 183 |
  | excluded | 107 |
  | conditional (missing 1–2 items) | 43 |

- 23 cases have at least one conditional option that is relevant or open.
- **Candidates with an unknown, by kind:**

  | kind | candidates |
  |---|---|
  | page not readable | 624 |
  | unit conversion unknown ("2 chicken breasts" against 500 g; "2 garlic" against 8 cloves) | 539 |
  | ingredient not in the reviewed diet list | 152 |
  | time not stated | 39 |

Blocker defects fixed with regression tests:
- Recipe alternatives ("butter (or oil)", "avocado oil (or cooking oil)") are now matched against inventory and the
  declared staples.
- `home_v1` declares olive oil, vegetable oil, salt and pepper as staples. An earlier note of mine said the kitchen
  has no oil or salt. **That was wrong.**

Policy, not code (your decision): count↔weight conversion (it needs per-item weight facts), and the closed-world
diet list.

## 6. "Slow cooker chili" with no slow cooker

- **Search:** both the dish and the equipment stay in it: `slow cooker chili`, then broad `chili`.
- **Conflict note** (non-blocking), shown in the app and the next steps: "You asked for slow cooker chili, but this
  kitchen does not list one (slow cooker). I kept 'slow cooker' in the search: recipes that need one are marked
  'needs a slow cooker', and recipes cooked another way are labeled 'alternative: not a slow cooker recipe'. Is there
  a slow cooker the kitchen list is missing?"
- **Requirement:** a recipe whose title names the appliance requires it, even if no step mentions it.

## 7. Search provider

- The provider is chosen explicitly with `RECIPE_SEARCH_PROVIDER` (default `brave`).
- `SERP_API_KEY` being present no longer selects SerpApi. SerpApi runs only when `RECIPE_SEARCH_PROVIDER=serpapi`.
- A missing key for the selected provider is an error, with no fallback.
- **Verified with 4 real Brave searches** (slow cooker chili, vegan dinner, chicken curry, chicken soup -noodle):
  8–10 results each, under 1 s, and the `-noodle` exclusion was honored.
- Rate-limit headers read `50, 0`; what the monthly figure means for Jack's plan is unknown.
- Live exploratory runs on Brave require `--max-searches`.

## 8. Fixes since run1 (each has a regression case or test)

- The planner ignores food words from earlier meals (H03).
- Equipment the user asked for is never excluded (T05).
- Roundup titles now include meals, dinners and dishes; a round with no readable recipe page retries with
  "recipe" (N13).
- "lunchbox" is read as lunch (N08).
- "pork-free" becomes a `-pork` exclusion instead of a search word (M01).
- `_alternatives` no longer crashes on a bare "or".
- Inventory and staples accept the alternatives a recipe lists.
- Intent words count in ranking; relevance ranks before the number of shortfalls; requested equipment is checked; the
  kitchen-conflict note.

Results: 231 unit tests pass. The offline dev eval holds at 0 false eligible and 32/32, with coverage 85 → 87/156.
Regression interpretation is 100/100 exact. Fresh-2 interpretation **before** its fixes was 3/10 exact with 2
critical: that is the honest generalization number for the rule parser.

## 9. Not done, and why

- **Model-parser comparison:** needs an approved budget. Estimate ≈ $0.15 for 100 cases at ~$0.0015 per call.
- **Fresh live set:** waits for the request-handling improvements above.
- **Repeats:** paused at your instruction.

---

# Part 2: model parser, Recipe IR on a shortlist, fresh live set (2026-12-05, later)

Jack approved $0.50 for the parser comparison and $20 for the session. Every model call goes through a ledger,
`runs/model_spend.jsonl` (`recipe_agent/model_budget.py`), with a cap from `RECIPE_MODEL_BUDGET_USD`, default $5.

## A. Parser comparison on the saved requests (offline replay of recorded model responses)

- **Model:** `anthropic/claude-haiku-5.5` via OpenRouter.
- **Prompt:** `explore-v2` in `request_llm_explore.py`. The frozen formal prompt in `request_llm.py` is untouched.
- **What the prompt reads and keeps:** the whole conversation; dish words in the person's own phrasing; recent meals;
  variety wishes; contradictions; requested equipment.
- **Prompt changes before the full run:** two schema rules (wishes are soft unless insisted on; a later restriction
  drops a conflicting preference). They came from 2 smoke cases (T05, F02).
- **Deterministic layer** (`validate`, `floor`):
  - time limits must be positive numbers, grounded in the stated number;
  - a negated cuisine becomes "anything but"; a negated ingredient becomes an exclusion;
  - the rule parser acts as a floor for hard restrictions, hard uncheckable requirements, blocking questions and
    meal history.
- **Two scorings:**
  - strict: the original labels;
  - phrase-aware (`explore.relax`, the same for every arm): a dish phrase kept in the person's words is not counted
    as invented.

Clear cases (critical errors count separately); "rules after fixes" were debugged on these very cases:

| set | rules, before fixes | rules, after fixes* | model raw | model + validation | model + validation + floor |
|---|---|---|---|---|---|
| suite, 83 clear: strict exact / critical | 39 / 12 | 83 / 0 | 62 / 9 | 65 / 6 | 65 / 5 |
| suite, phrase-aware exact / critical | 40 / 12 | 83 / 0 | 71 / 6 | 75 / 3 | 75 / 2 |
| fresh-1, 18 clear: phrase-aware | 12 / 2 | 18 / 0 | 14 / 2 | 15 / 1 | 14 / 2 |
| fresh-2, 10 clear: phrase-aware | 3 / 2 | 8 / 0 | 8 / 1 | 8 / 1 | 9 / 0 |
| ambiguous (suite 17), phrase-aware | 10 / 5 | 17 / 0 | 11 / 4 | 13 / 2 | 12 / 3 |

**What the remaining "critical" errors are,** in the floored arm:
- **Redundant duplicates:** "exclude egg" alongside "egg-free"; "exclude peanut" alongside "nut-free".
- **A disputable label:** "stovetop only" read as also "no microwave". Adding "no blender" is a real but minor
  over-reading.
- **One ambiguous case:** T03, microwave only.

No restriction is missed in the floored arm.

**Model failures the deterministic layer fixes:**
- empty or off-by-one time limits ("under 15 min" → 14);
- "not Japanese" or "anything but Italian" output as a *required* cuisine;
- a peanut allergy given as an ingredient exclusion instead of nut-free;
- "vegan" dropped from "vegan omelet with real eggs" in one of two runs;
- "same as last night" with no memory and no question.

**Stability:** 30 cases were asked again. 19 had identical constraints, and 26 had the same verdict.

**Cost:** 160 calls cost $0.044, mean latency 1.6 s.

**Choice for the application:** model + validation + rule floor. The rule parser remains the selectable baseline
(`RECIPE_PARSER=rules`).

## B. Wired into the application

- **Request parsing:** `recipe_agent/parsing.py`, selected with `RECIPE_PARSER` (default `model`). A failed or
  over-budget model call is an error; there is no silent fallback. Fixture mode stays model-free unless asked.
- **Trace:**
  - a `parser` event: which parser ran, plus the corrections validation or the floor made;
  - a `model_call` event for each call: model, cost, latency, tokens.
- **Results:** `result.parse` and `result.semantic`.
- **UI:** the status line shows the parser and model cost; each card is tagged "steps checked by Recipe IR" or
  "preliminary step check".
- **Recipe IR on a shortlist** (`agent._semantic_shortlist`):
  - every page is ingested cheaply (JSON-LD plus cue pre-screen) and checked;
  - after the search loop, only the top 3 readable, non-excluded candidates get Recipe IR, in parallel and
    budget-checked;
  - those 3 are re-checked and re-ranked; the rest stay marked preliminary.
- **Selection** (`/api/select`): a candidate without Recipe IR is extracted from the cached page first, so the
  handoff is never built from the pre-screen alone. If extraction can't run, the handoff says "NO Recipe IR".
- **Status endpoint:** `/api/model_status` returns spend, cap, parser and extraction model.

## C. One complete request through the intended pipeline

Request: "quick vegetarian dinner for 2 with chickpeas and spinach, no oven". Kitchen `home_v1`, home_cook profile.
Saved in `runs/demo/demo1/`.

| step | what happened | calls | cost | time |
|---|---|---|---|---|
| model interpretation | vegetarian (hard), no oven (hard), chickpea + spinach (soft), 2 servings; no corrections needed | 1 Haiku 5.5 | $0.0003 | 2.1 s |
| Brave discovery | `vegetarian chickpea spinach stovetop dinner` plus 2 revisions | 3 searches | Brave plan | <1 s each |
| ingestion + checks | 18 fetches, 17 candidates (JSON-LD), cue pre-screen, all checks | none | $0 | ~10 s |
| Recipe IR shortlist | top 3, all valid; labels unchanged (missing_ingredients) | 3 Haiku 5.5 | $0.0196 | 39–45 s each, 44.5 s wall (parallel) |
| ranking + selection | "Vegan Chickpea and Spinach Stew" (best-ranked with Recipe IR) | none | | |
| handoff | 14 steps, dependencies from Recipe IR (validated), job compiled, schema ok, no cycles; eligibility **blocked** (missing vegetable broth) | none | | |
| robot recheck (no search) | all top candidates need assistance for the `chefbot_real` profile | none | | |
| **total** | | **4 model calls, 3 searches** | **$0.020** | **57 s** |

An app-API run of "slow cooker chili for 4":
- the trace showed the parser, the parse call ($0.00025, 2 s), the kitchen-conflict note, and 3 Recipe IR calls;
- Recipe IR cost $0.031 in total;
- one extraction took 122 s, so wall time was 128 s;
- chili recipes ranked first.

**Remaining blockers** (from the demo and the app run):
1. **Unit gaps:** volume against count or mass ("1 cup spinach" against 300 g; "tomatoes, 1 cup" against 4). These
   need per-item size or density facts, which is your policy decision.
2. **Real missing items:** vegetable broth, tomato paste.
3. **Generic names:** "neutral oil" isn't matched to the declared vegetable-oil staple.
4. **Latency:** Recipe IR extraction takes 40–120 s; parallel runs make wall time the slowest single extraction.
5. **Robot profile:** chefbot_real needs assistance for these recipes; capability gaps are listed per step.

## D. Fresh-3 live set (12 new requests, `fresh_v3.yaml`, written before any run; expectations are mine, not reviewed by Jack)

Saved: `results/fresh3/live.jsonl` (one row per case) and `results/fresh3/run.log`. Raw pages and model responses are in
`runs/demo/fresh3_*` (local, git-ignored). Kitchen `home_v1`, profile `home_cook`.

**Model path (live):** model parse + validation + rule floor → Brave → ingestion → Recipe IR on the top 3 → checks →
ranking → selection and handoff. **Baseline (offline):** the rule parser's reading of the same requests, checked against
the same recorded candidates. The baseline's own retrieval was not run, which would have needed its own searches.

| | Model path | Rule baseline (offline) |
|---|---|---|
| Interpretation exact / critical | 8 / 1 (L07); L12 exact but blocked by an unneeded question | 8 / 0 |
| Brave searches | 31 of 48 (3–4 per case; 0 for L07 and L12) | 0 |
| Model cost | $0.30 total; $0.019–0.047 per searched case | $0 |
| Wall time, searched cases | 61–192 s; Recipe IR is 50–182 s of that | n/a |
| Relevant titles (cases with a pattern) | 12–15 per case; top 3 all relevant in every searched case | same candidates |
| Eligible | 0 | 0 |
| Conditional (missing only 1–2 items, no unknowns) | L06: 1, L11: 2 | same |
| Handoffs | 10 built, all compiled with Recipe IR dependency edges, all eligibility = blocked | n/a |

**Interpretation differences:**
- **Rules better:** L07 ("20 minute weeknight pasta, I have one pot"). The model made "one pot" a HARD
  unsupported requirement, which produced a blocking question before any search, and it invented a hard "no oven".
  L12 ("surprise me, but nothing spicy") is similar: "not spicy" became a hard unsupported requirement and a blocking
  question, so no search ran. The rule parser did neither. **This is the clearest model-path regression: an
  uncheckable requirement should not stop the search.**
- **Model better:** L01 and L04 (kept dish wording: ramen, pancakes; the rules missed it); L02 and L08 (kept "lemony",
  "light" and "meal prep" wishes).
- **Small model errors:** L02 dish "lemony chicken" (not critical); L06 "frozen pea" as a required ingredient; L09 an
  invented "avoid pizza" variety wish from "we had pizza last night", which the prompt says not to do.

**Why nothing is eligible (not a retrieval problem):**
- **Missing ingredients:** every selected recipe needs items `home_v1` doesn't list (broth, miso, orzo, prawns, ...).
- **Unknown checks:**
  - Step pre-screen on candidates without Recipe IR: about 1,450 "instruction not interpretable" unknowns.
  - Unit conversions with no stated fact (ml vs g or count: ginger, lemon, garlic): 84.
  - Diet-list gaps: 52.
  - No amount stated: 21.
- **L11 air fryer:** the kitchen-conflict note appeared as intended.

## E. Changes after fresh-3 (made only after its results were saved)

### E1. Rule floor and validation, case by case
The rule floor stays a safety net, not an authority. It adds a rule-parser hard constraint only when the model has
nothing for the same food or limit, and only if all of these hold:
- **Grounded:** the source text occurs in the conversation, and every addition is noted with `(source: '...')`.
- **Not broadened:**
  - A peanut allergy stays "exclude peanut", never nut_free. The floor converts it, and validation narrows a model's
    nut_free when only peanuts are named.
  - An egg exclusion the model already has is not turned into an egg_free diet.
- **Not withdrawn later:** "actually dairy is fine" (tested).
- **Not an invented time threshold:**
  - Validation drops a model time limit that has no stated number, keeping the words as a soft unchecked wish.
  - The rules' "quick ≈ 30 min" is soft and never floored.
- **Strict vs inclusive time kept:** a new `Constraint.comparison` field. "under 15" means < 15; "15 or less",
  "at most", "within" and "in 15 minutes" mean ≤ 15. The checker and the UI use it.
- **No inferred variety wishes:** a variety wish the rule parser inferred from meal history is not floored (F15).

Every skip is noted too. Replay of the recorded model responses (130 clear cases, no new calls):

| Arm | Exact | Critical |
|---|---|---|
| Validation only | 94 | 11 |
| Old floor | 92 | 11 |
| **New floor** | **95** | **8** |

| Case | Effect of the floor |
|---|---|
| H05 | **helps:** blocking question for "same as last night" |
| X07 | **helps:** soy exclusion the model missed |
| M08 | **helps:** vegan constraint for "vegan omelet with real eggs" |
| D14, P07, P15, T11 | **helps:** hard unchecked requirements (honey exception, pantry only, no shopping, no cooking) |
| H10, F11, N12 | **hurt** under the old floor (egg_free added on top of the model's egg exclusion); now skipped |
| D02 | **old floor broadened** peanut → nut_free; now skipped. Still scored critical, because MY case expectation (cases_v1 D02) says nut_free. It contradicts Jack's new rule; I have not edited it and need his decision |
| F15 | old floor added an inferred "avoid japanese/sushi" against a Japanese request; now skipped |
| F09 | floor adds hard "exclude shrimp" from "skip the shrimp, use chicken"; tolerated by the case; arguably a swap, not a restriction |

### E2. Recipe IR gates the handoff
`build_handoff` sets `eligibility="eligible"` only with `validation.recipe_ir == "valid"`. If IR failed or was never
run, the handoff is blocked with a `handoff:recipe_ir` blocker. Tests cover: valid → eligible; extraction_errors,
invalid or missing → blocked. One older fixture test had asserted an eligible handoff WITHOUT IR, which was exactly
this gap; it now asserts blocked.

### E3. Recipe IR findings drive recovery
Recipe IR now runs inside each search round instead of once at the end:
1. **Round 1:** the top 3 candidates are extracted.
2. **Next candidates:** while fewer than `max_results` candidates are eligible with valid IR, the next
   preliminary-eligible candidates are extracted, 3 at a time. The cap is `Budget.max_ir` (9), and every call is
   checked against the model spend cap.
3. **Revised search:** disqualifications become `findings` and go into the revise step's diagnosis, so the next
   query is planned from validated blockers. The request is never changed.
4. **Stopping:** the "enough results" check counts only IR-validated eligible candidates.

Offline tests with a forced-failure extractor confirm the next candidates are assessed, the cap holds, the request is
unchanged, and nothing unvalidated is shortlisted.

### E4. Same recipe, three controlled kitchens (`two_snapshots.py`, no search, no model calls)
- **Recipe:** "Egg Fried Rice" (bluedragon.co.uk), Recipe IR extracted live in fresh-3 L06, valid.
- **Request:** L06 unchanged ("eggs, rice and some frozen peas, dinner for one"), with the same checks.

| Snapshot | Handoff | Why |
|---|---|---|
| sufficient | **eligible** | everything passes. Soy sauce 250 ml vs 5 g needed uses the stated fact "15 ml = 17 g"; spring onion "1 bunch" vs 0.25 needed uses "1 bunch = 6 count" |
| missing_egg | **blocked** | "not in the kitchen: 4 eggs" |
| no_unit_facts | **blocked** (needs clarification) | soy sauce and spring onion: "no conversion between these units without a density or size"; nothing guessed |

- **Unit facts:** these are a new optional `unit_facts` list on a kitchen item, e.g.
  `{amount, unit, equals, equals_unit, source}`. The two facts here are marked FIXTURE values, stated for the test
  and not measured.
- **Matching gap found:** a kitchen item named "frozen peas" did not match the recipe's "pea". The fixture uses
  name "peas" with state "frozen".

### E5. Results arrive progressively
- **Live updates:** `run_agent(progress=...)` pushes the current ranking after each round's checks and after every
  Recipe IR result (results are taken as they complete, not in submission order). `/api/job` returns these while
  the run continues.
- **Card states:** each card shows "preliminary: steps not checked yet", "checking steps (Recipe IR)…", "steps
  checked by Recipe IR" or "Recipe IR failed: cannot be handed off". An eligible card without IR reads
  "Fits (preliminary)".
- **Timing:** `result.timing` records `first_results_s` and `validation_complete_s`.

Live probe ("spinach omelet for 2", home_v1; `results/progress_probe_omelet.json`):

| Event | Time |
|---|---|
| First (preliminary) cards | **4.8 s** |
| 1st Recipe IR result | 42 s |
| 2nd Recipe IR result | 42 s |
| 3rd Recipe IR result | 52 s (validation complete: **52.4 s**) |
| Round-2 cards, run done | 59.8 s |

Cost: 3 Brave searches, Recipe IR $0.019. Nothing was eligible: every candidate lacks some ingredient in home_v1.
Trade-off: IR inside the loop means round-2 search waits for round-1 IR (about 47 s here).

### Still open
- **Model-path blocking (L07, L12):** an uncheckable hard requirement ("one pot", "not spicy") produces a blocking
  question. Proposed fix: do not block the search, ask after showing results.
- **D02:** the expectation conflicts with Jack's peanut rule; needs his decision.
- **Kitchen names with state words:** "frozen peas" doesn't match the recipe's "pea".
- **Round 2 waits on IR:** overlap IR with the next round's search.
