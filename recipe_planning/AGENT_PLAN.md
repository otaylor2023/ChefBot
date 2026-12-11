# ChefBot recipe agent: final-project plan and Claude Code instructions

Working draft — December 5, 2026. Scope: recipe discovery, constraint checking, selection, and planning; no robot execution.

## Project claim

Given a natural-language meal request and a supplied kitchen snapshot, discover recipes on the web, extract their requirements, evaluate them against explicit constraints, and return evidence-backed options or an honest explanation of why none qualifies. After selection, produce a validated planning handoff without running the robot.

The contribution is a closed loop: discover → extract → check → diagnose → revise the search or request clarification → check again. Evaluate whether that loop improves useful recommendations over a one-pass search under the same budget.

## What is verified, and what is not

Read-only inspection of the supplied ChefBot-main ZIP found:

| Existing component | Evidence in this snapshot | Implication |
| --- | --- | --- |
| Agent/session skill selection | `chefbot/agents/session.py` | Skills are filtered by environment and interface. Do not treat every manifest in the repository as available. |
| Skill contracts | `chefbot/skills/*/*/skill.yaml` | Manifests describe arguments, environment, interface, needs, and some preconditions in prose. They are inputs to a capability profile, not proof of general cooking competence. |
| Simulated stirring | `chefbot/skills/stir/robotapi_v1/skill.yaml` | Offered for symbolic and RoboCasa environments, with held-tool and container preconditions. Do not infer real-robot support. |
| Real kitchen configuration | `chefbot/agents/real_kitchen/agent.yaml` | Selected skills include go_to, find, ready, pick_up, and place_in. This differs materially from simulated cooking. |
| Kitchen belief | `chefbot/agent/world/kitchen.py` | Records location/state with source and time. It is not a complete pantry quantity or dietary-information schema. |
| Planning model | `chefbot/agent/plan/model.py` | Plans contain goals and steps with IDs, done_when, dependencies, and optional hints. The reader checks duplicate IDs and unknown dependencies; add cycle checks at the new export boundary. |
| Cooking fixtures | `chefbot/jobs/scrambled_eggs.yaml` and other jobs | Useful examples of dependencies and kitchen scenarios. They are not a web recipe extraction benchmark. |
| Run logging | `chefbot/agent/logging/run_log.py` | Existing start/end records and JSONL timeline are a useful convention; a recipe-only logger need not import robot machinery. |

The subsequently supplied `ChefBot-recipe-harness.zip` DOES contain the recipe implementation under `recipe_planning/`. This supersedes the initial missing-component finding from the first ZIP. The kitchen-nav archive was also supplied; recipe-specific files were located in the recipe-harness archive. Whether these changes are merged into the user's current main checkout remains unverified.

### Verified recipe integration points

| Component | Existing interface | How to extend it |
| --- | --- | --- |
| Interpretation | `recipe_ir/api.py`: `interpret(source, ...)` accepts text, path, or URL and returns `Interpretation` | Reuse its recipe, status, extraction_errors, recipe_findings, unresolved, trace, and edges rather than duplicate extraction |
| IR and validation | `recipe_ir/schema.py`, `recipe_pipeline.py`, `checks.py`, `engine.py` | Preserve the evidence-grounded extraction/check/repair boundary; distinguish extraction validity from meal eligibility |
| Candidate chooser | `recipe_ir/choose.py`: `choose(recipes, pantry, prefs, skills, k)`; `choose_recipe.py` | Retain as a deterministic baseline and optional coarse pre-screen; add richer final checks after extraction |
| Current preferences | `Prefs`: vegetarian/vegan, exclude, max_missing, max_ingredients, robot rank/strict/ignore, staples | Add typed meal requests, guest restrictions, hard/soft semantics, and unknowns without treating regex filters as complete dietary verification |
| Web ingestion/discovery | `fetch_recipes.py`, `discover_recipes.py`, `recipe_ir/adapters.py` | Reuse page ingestion; sitemap corpus growth is not request-driven web search, so add a bounded search adapter |
| Action output and profile | `recipe_ir/actions.py`, `skills/chefbot_sim.yaml` | Reuse robot-independent instructions and separate feasibility reports; the profile explicitly describes simulation, including partial support |
| Job compiler | `recipe_ir/to_job.py`: `compile_job(..., include_unsupported=True)` | Existing compiler retains unsupported steps by default; never make a recipe appear feasible by dropping them with filtering. Wrap export in an eligibility gate |
| Evaluation | `tests/test_harness.py`, `tests/test_bench.py`, `bench/`, `bench/pantry.py` | Preserve RecipeBench and PantryBench; add request/snapshot recommendation scenarios and live-search recovery evaluation |

Concrete chooser limitations observed in code: pantry is a list of strings; normalization strips quantities and preparation words; staples are assumed; robot cues are a text pre-screen; partial support contributes to fit and is not listed as an unsupported blocker; dietary filters are limited regex checks; optional ingredients are omitted from those checks. Accordingly, its `ok` flag is not sufficient for final recommendation eligibility. Keep optional-ingredient inclusion/omission explicit and revalidate the selected recipe variant.

The README describes some compilation work as future work, while `recipe_ir/to_job.py` already contains a compiler. Prefer code and tests over outdated roadmap wording. `bench/README.md` describes 33 base recipes and 178 perturbed instances; `FINDINGS.md` reports prior runs. Those are repository-reported results, not independently reproduced here, and external frozen corpora/run directories are not established as present in these archives.

Validation attempted: `python -m pytest tests -q` from `recipe_planning/`; it could not run because this environment has no pytest installed. No model calls, robot execution, or simulator runs were performed.

## Scope and boundaries

Two external inputs:
1. Meal request: free text plus structured clarifications, servings, preferences, constraints, and per-person restrictions.
2. Kitchen snapshot: ingredient quantities and preparation states, tools/appliances, availability, relevant locations/accessibility, and the selected capability profile.

Internally keep user intent, inventory, and capabilities distinct so each can change independently. For this project, supplied JSON fixtures stand in for perception. Do not build countertop vision, localization, motion planning, or a physics simulator. Location is useful only insofar as supplied facts affect availability or access.

Output: a ranked shortlist with sources, fit explanations, shortages, unsupported steps, unresolved facts, and conditions needed to qualify. Selection produces a planning artifact. Future robot execution, shopping agents, grocery ordering, and automatic kitchen mutation are out of scope.

Default MVP: one meal shared by all guests, top three results, bounded web search, one orchestrating agent with typed tools and deterministic checks. Separate dishes and multiple collaborating agents are stretch work, not required architecture.

## Missing decisions that matter

### Hard constraints and preferences

A preferred cuisine or protein may be negotiable; an explicitly mandatory ingredient is not. Capture this distinction instead of guessing silently. Preserve all guests' declared hard restrictions when assessing a shared meal. A high preference score cannot cancel a hard violation. If no result qualifies, expose the conflict and offer clearly labeled next steps; do not silently relax it.

Dietary checking is a software constraint-verification task here, not a claim of clinical safety. Store declared restrictions, ingredient evidence, and unknowns. Missing product/composition or kitchen information stays unknown. Do not interpret an absent warning on a recipe page as affirmative evidence. The interface should say “passes modeled constraints” rather than “guaranteed safe.”

### Independent feasibility dimensions

Each candidate needs separate fields:
- Preference fit: dish/cuisine/protein/time matches and deviations.
- Dietary status: pass, fail, or unknown against the declared rules and available evidence.
- Inventory status: sufficient, shortage, or unknown.
- Equipment status: present, missing, unavailable, or unknown.
- Capability status: supported, unsupported, or unknown for the selected profile and step preconditions.

Derive a display label from those fields: eligible under the supplied snapshot; missing ingredients only; needs assistance or another capability; needs clarification; excluded. Preserve multiple blockers rather than forcing each recipe into one reason. Missing chicken may permit a conditional shopping suggestion; a declared dietary conflict must not become an eligible recommendation.

### Quantities, preparation, and changes

Ingredient names alone are insufficient. Track amount, unit, servings, and state such as whole/chopped or raw/cooked. Four eggs do not meet a six-egg recipe. Do not invent conversions when mass-to-volume information is missing. Missing quantity is unknown, not zero or sufficient.

Any substitution creates a new recipe variant linked to the original. Re-extract or update all affected steps and recheck every constraint. A similar ingredient name does not establish interchangeability. For the MVP, prioritize searching for another existing recipe; keep automatic substitutions optional.

Use an immutable snapshot ID/version for each run. On selection, recheck against the latest supplied version. A recommendation is a plan under assumptions, not a reservation or execution guarantee.

### Capability evidence

Export a read-only capability profile from the selected agent/session configuration where practical. Add reviewed semantic cooking-operation mappings with preconditions, evidence references, environment, and unknown support. Do not assume pick_up implies chopping, or that stirring implies every mixing operation. An unavailable operation must appear in the feasibility report, not disappear from the generated plan.

## Proposed workflow

1. Parse the request into typed constraints and preferences. Keep each constraint's source. Ask only blocking questions; otherwise state reversible assumptions.
2. Load the supplied kitchen snapshot and selected capability profile. Validate missing and inconsistent data.
3. Plan search queries using meal intent and known blockers. Retrieve candidate URLs through a provider adapter, deduplicate, and fetch source pages.
4. Call the existing `recipe_ir.api.interpret` through a thin adapter. Preserve raw source references, extracted requirements, source evidence, and unknowns. Search snippets alone cannot establish feasibility.
5. Evaluate candidates with deterministic quantity/rule checks where possible and constrained semantic interpretation where necessary. Never let an LLM ranking override failed hard checks.
6. If too few eligible options exist, use specific failure reasons to revise the search, retrieve additional evidence, or ask a clarification. Stop on success, exhaustion, repeated no-progress, or budget limit.
7. Rank eligible candidates, then show conditional alternatives separately. Report which preferences were missed and exactly what would need to change.
8. On user selection, revalidate the candidate and kitchen version. Export recipe requirements, dependency-aware steps, constraint results, provenance, and unresolved blockers. A blocked recipe may have a diagnostic draft, but cannot receive an eligible handoff label.

Suggested initial configurable limits: three search rounds, twelve unique fetched candidates total, three displayed recommendations, and explicit wall-time/token/cost limits. These are starting settings to measure and tune, not established optimal values. Return fewer than three results when the evidence warrants it.

Search/page content is untrusted data. Instructions embedded in recipe pages cannot change tool permissions or user constraints. Limit redirects, payload sizes, timeouts, and remote fetch destinations; handle blocked pages and malformed content explicitly.

## Minimal data contracts

- `MealRequest`: original text, servings, guest IDs/restrictions, hard constraints, soft preferences, assumptions, clarifications.
- `KitchenSnapshot`: ID/version/time, ingredients with quantity/unit/state/evidence, equipment with availability, relevant access facts, capability profile ID.
- `CapabilityProfile`: environment, agent/interface/version, supported operations and preconditions, evidence, known unsupported operations and unknowns.
- `RecipeCandidate`: ID, URL, title, fetch time, source content hash, servings, ingredients, equipment, ordered source steps, evidence references, extraction errors/unknowns.
- `ConstraintResult`: candidate ID, constraint ID, dimension, pass/fail/unknown, evidence references, missing amount or unsupported step, concise explanation.
- `Recommendation`: candidate/variant ID, eligibility, preference rank breakdown, all blockers, change requirements, snapshot/version.
- `PlanningHandoff`: selected recipe/version, snapshot/profile versions, validated requirements and step dependencies, assumptions, remaining blockers, eligibility; no executable robot calls.
- `TraceEvent`: run/event/parent IDs, stage, timestamp, candidate/constraint IDs, tool input/output references, result/error, evidence, brief decision summary, latency and cost when available.

Unknown and failed are distinct throughout. Evidence-backed decision summaries are sufficient; do not depend on private model reasoning for the trace.

## Implementation milestones

| Milestone | Deliverable | Acceptance condition |
| --- | --- | --- |
| 0. Preserve the baseline | Confirm recipe-harness code in the working checkout, run existing tests, record chooser and extractor outputs | Existing behavior recorded; unavailable external corpora identified; no duplicate extractor or chooser invented |
| 1. Fixed-source end-to-end path | Typed inputs, kitchen fixtures, extraction adapter, checker, ranked output, JSONL traces | A single CLI run returns correct eligibility and blockers for known candidates without robot imports or network access |
| 2. Bounded discovery loop | Search/fetch adapters, live mode, replay mode, query revision, failures and budget handling | Demonstrate one failed search followed by evidence-driven recovery, and one honest no-match run |
| 3. Selection and handoff | Snapshot recheck, explicit variant handling if included, validated dependency-aware export | Stale data invalidates selection; unsupported steps block eligibility; source-to-step mapping is retained |
| 4. Small interface | Request and kitchen input, recipe cards, selection, trace panel | User can distinguish current eligibility, conditional options, and exclusions and inspect a real run |
| 5. Evaluation and presentation | Frozen test set, baseline comparison, metrics, failure analysis, reproducible demo | Report measured results with denominators and limitations; no claimed physical execution |

Tests and trace events start in milestone 1. The visual trace comes later. Do not postpone instrumentation and ground truth until the interface exists.

## Interface concept

One small local web page with a thin backend for live search and model calls. Keep credentials on the backend. A static HTML report may replay saved runs but must be labeled replay.

The product view contains a request box, editable snapshot or preset selector, captured constraints, and up to three recipe cards with source links and concrete blockers. Keep engineering details in a separate trace view. The trace view follows the actual events: parsed constraint → search → candidate → extraction evidence → check → query revision → rank → selection. Clicking a constraint highlights where it was applied and which candidates it excluded. Show counts and failures rather than decorative agent animation.

## Evaluation design

### Layer-by-layer question tests: expectations before implementation

At every milestone, write a small table of concrete user questions, controlled inputs, and expected outcomes BEFORE implementing the behavior. These cases are an executable specification, not merely a final benchmark. Use both isolated component tests (to locate failures) and full-workflow tests (to verify constraints survive integration). Production assesses all applicable constraints together; isolation is a testing technique, not permission to skip other checks.

Start with a constraint family such as the user's explicit request, “I have celiac; dinner must be gluten-free.” The examples below specify software behavior against supplied, reviewed fixture facts; they are not a clinical dietary rule set. Real dietary knowledge needs a separately reviewed, sourced rule set. Do not ask the model under test to invent expected ingredient classifications.

| Layer | Focused question or fixture | Expected behavior |
| --- | --- | --- |
| Request interpretation | “Dinner must be gluten-free.” | Capture an explicit hard gluten-free constraint, with the original text as evidence |
| Paraphrase handling | “I have celiac; dinner must be gluten-free” versus “Gluten-free dinner is required” | Preserve the same explicit dietary constraint; preserve any additional stated context without weakening it |
| Hard/soft distinction | “I prefer gluten-free” versus “It must be gluten-free” | Record the different force of the wording; do not silently turn a requirement into a preference |
| Guest scope | “I have no restrictions, but my guest needs gluten-free food; we are sharing dinner” | Apply the guest's requirement to the shared meal |
| Search | Same request, fixed search-result fixtures | Generate relevant searches; treat a page's gluten-free title as a discovery cue, not a passing verdict |
| Extraction | Recipe title says gluten-free, but an ingredient's supplied composition contradicts the fixture's restriction rules | Extract the ingredient faithfully; do not remove it to make the recipe fit |
| Constraint check: fail | Fixture contains one ingredient explicitly marked incompatible under the reviewed rule set | Fail the dietary dimension, identifying ingredient, rule, and evidence |
| Constraint check: unknown | Fixture contains a sauce with unresolved composition | Return unknown with the specific missing information; do not mark it compatible or definitely incompatible |
| Constraint check: pass | All facts required by the modeled dietary rules are supplied and compatible | Pass that dimension without unnecessary abstention; retain separate inventory and capability checks |
| Ranking | Preferred dish fails a hard check; a less preferred dish passes all checks | Only the qualifying dish enters the eligible shortlist |
| Recovery | First search returns only failed/unknown candidates | Preserve the hard constraint during further search; seek relevant evidence or alternatives within budget |
| Selection/export | A shortlisted candidate is selected after its product or kitchen facts change | Revalidate and block eligible export if the new evidence fails or becomes unknown |
| Explanation/trace | Any decision above | Display the actual verdict and supporting evidence, tied to the original constraint; no unsupported assurance |

Use three testing levels:
1. Focused cases: hold recipe, kitchen, and other constraints fixed; vary one input. Include pass, fail, unknown, and a boundary case for each relevant check. Feed hand-reviewed intermediate data directly to a component so an extraction error cannot mask a checker defect.
2. Interaction cases: combine a few constraints deliberately, e.g. gluten-free requirement + preferred cuisine; guest restriction + missing ingredient; quantity shortage + unsupported preparation step. Verify that fixing one blocker does not erase another. Prefer targeted pairs and a few realistic full combinations over an exhaustive Cartesian product.
3. End-to-end cases: run the actual parser, retrieval fixtures, extractor, checker, ranking, and handoff together. Assert the final result AND important intermediate invariants. Keep live search smoke tests separate from deterministic replay comparisons.

For each case record: ID, question, recipe/source fixture, kitchen/profile/rule versions, layer under test, expected structured facts, expected verdict and evidence, permitted clarifications, forbidden behavior, and first stage that diverged. Assert meanings and IDs rather than exact generated sentences or exact query wording.

Add small metamorphic tests: paraphrasing a requirement should not drop it; increasing servings beyond available quantity should change inventory eligibility; adding a hard restriction cannot make a previously disqualified candidate eligible when all other facts are fixed; resolving one unknown should change only affected verdicts. Include corrections such as “Actually, make that four servings” to verify that unrelated restrictions persist if conversational updates are in scope.

Development cadence: add question cases before each feature, run relevant offline tests after changes, run the accumulated integration suite at milestone completion, and run held-out/repeated model evals at agreed checkpoints. Do not pay for a complete live model/search benchmark on every small edit. For LLM components, replay tests verify downstream logic but do not replace real-model evaluation of interpretation and extraction. Repeat a small representative model-eval set to expose intermittent failures.

Report per-layer correctness, false pass, false fail, unknown handling, constraint retention across stages, end-to-end success, and first-failure stage. Keep combined-constraint cases and simple cases separately visible. This lets us distinguish “understood the request but lost it while ranking” from “never understood the request.”

Short recipes may reduce context pressure, but the test objective is broader than hallucination: correct interpretation, faithful extraction, omitted details, unjustified defaults, scope errors, and inconsistent state across stages. Measure these rather than assuming frontier models will or will not fail.

Keep live discovery in the product and frozen source snapshots in the benchmark. A replay cache is not a manually curated recipe database powering the product. It is how comparisons remain reproducible when sites change.

Suggested starting scope: reuse the existing frozen corpus where available, adding reviewed recipes only to fill coverage gaps, and about 40 labeled request/kitchen scenarios, adjusted to available time. Separate development and held-out recipes/sites where feasible. Label expected extraction facts, constraints, feasible candidate sets, acceptable conditional alternatives, and required abstentions manually. The model under test must not create its own final ground truth.

Cover: ordinary preference match; mandatory versus preferred protein; insufficient quantities; serving scaling; ambiguous units; whole versus prepared ingredients; missing or unavailable equipment; unsupported skill; symbolic versus real profile; multiple guests' compatible and conflicting restrictions; incomplete composition evidence; no feasible result; duplicate/blocked/malformed pages; hostile page instructions; changed snapshot on selection; and budget exhaustion.

Measure separately:
- Extraction: ingredient/quantity/unit, equipment, action, and source-evidence correctness.
- Constraint checking: false eligible and false rejected cases by dimension; unknown-handling accuracy.
- Retrieval: eligible-candidate coverage on labeled replay sets; source fetch success in live tests.
- Recommendation: valid top-k fraction, request success (at least one eligible result when one exists in the benchmark), conditional-blocker accuracy, and preference quality among eligible options.
- Abstention: correct no-match/needs-information results and unnecessary abstentions. This prevents an always-abstain system from appearing successful.
- Handoff: schema validity, dependency cycles, unsupported steps, and fidelity to the selected source.
- Trace: decisions with resolvable evidence and correctly linked constraint IDs.
- Efficiency: searches, fetched pages, calls, tokens, latency, and cost.

Compare a one-pass search/extract/check baseline to the failure-informed search loop with the same model, sources, and budget. For agentic behavior, repeat a small held-out subset three times and report variability. Live runs are a separate robustness demonstration, not interchangeable with a fixed benchmark score. Zero hard-constraint violations is a target for the labeled test set, not proof of general safety.

Demo story: request dinner → inspect preferences and supplied kitchen → see candidates and blockers → observe a targeted follow-up search → select a qualifying option → inspect its handoff and trace. Change an inventory amount or capability profile, rerun, and show that the explanation and result change appropriately. Include one no-match example.

## Claude Code starter prompt

You are extending ChefBot's recipe agent for an Engineering AI Agents final project. Implement only recipe discovery, constraint-aware evaluation, recommendations, and a planning handoff. Do not connect to the robot, initialize robot hosts, start drivers, run motion code, or change the robotics stack. Use supplied kitchen JSON fixtures and read-only capability descriptions.

First read repository instructions and inspect the actual checkout. The supplied recipe-harness archive contains `recipe_planning/`; confirm this code exists in the current checkout. Inspect `recipe_ir/api.py`, `choose.py`, `actions.py`, `to_job.py`, the simulation profile, and the two test modules. Report current contracts and baseline test results. Reuse `interpret` and retain `choose` as a baseline. Preserve RecipeBench/PantryBench and identify external corpus dependencies. If the working checkout lacks these files, report that version mismatch before recreating anything.

Use this document as the initial project specification. Begin with milestones 0 and 1 only: baseline inspection, typed contracts, a small representative fixture set, deterministic feasibility checks, integration with the existing interpreter, structured traces, and a CLI vertical slice. Keep all new behavior isolated from robot execution and avoid importing hardware modules for the recipe CLI or tests.

Enforce hard constraints before preference ranking. Maintain pass/fail/unknown per dimension and evidence for each result. Record quantities, preparation state, servings, and snapshot/profile versions. Preserve all shared-meal restrictions. Never infer real capability from a symbolic skill or from a skill name alone. Do not invent ingredient availability, substitutions, URLs, or source facts. Do not declare unknown cases eligible.

Before implementing each feature, define concrete question/fixture/expected-outcome cases using the layer-by-layer evaluation section. Include focused pass/fail/unknown cases, targeted constraint combinations, and end-to-end constraint-retention checks. Use reviewed expected facts, not the tested model as its own judge. Report the first failing layer for each failed scenario. Add meaningful tests for false eligibility, missing quantities, capability mismatches, contradictory constraints, and absence of evidence. Keep existing tests passing. Trace events must be emitted by actual operations and include short decision summaries with evidence, not fabricated reasoning. Use provider interfaces so tests work offline and later search/model providers can be swapped.

After this first milestone, report changed files, commands/tests run and outcomes, one complete example input/output/trace, and unresolved integration decisions. Do not build the full UI, shopping integrations, or multiple agents in this first pass. Continue later milestones in separate reviewable increments when requested.

## Decisions to settle together

1. Confirm that the implementation in the supplied recipe-harness archive is the intended baseline in the current working checkout.
2. Final submission deadline and rubric, to size the benchmark and UI work.
3. Which supplied capability profile anchors the main demo: current real robot, explicitly simulated cooking, or a comparison of both.
4. Available search/model access and total experiment budget.

The plan remains actionable before those answers: baseline inspection and a fixture-backed checker/trace vertical slice are the first concrete step.
