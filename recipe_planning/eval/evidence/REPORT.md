# Recipe agent: evidence inventory and trajectory analysis (2026-12-07)

Owner: evaluation/evidence session. Worktree `mac_chefbot-eval`, branch `recipe-eval-evidence`, made from
`recipe-agent` 0fd8b62. No server restarts, no application-logic edits, no model or search calls. Spend: $0.
Updated 2026-12-07 late: harness fixes complete (e713b23); case draft 2 with independent labels and separate
scoring dimensions; RoboCasa evidence added as its own section (8), at a different revision from everything else here.

Reproduce (from `recipe_planning/`; reads the git-ignored `runs/agent` of the live checkout):
```
python3 -I eval/evidence/analyze.py --runs ../../mac_chefbot-recipe/recipe_planning/runs/agent --out eval/evidence/out
python3 -I eval/evidence/figures.py --out eval/evidence/out
```
Outputs: `out/metrics_dev_sessions.json`, `out/per_turn.{jsonl,csv}`, `out/selections.json`, `out/figures.html`.

## 1. What we can honestly report today

| Evidence | System | Cases | Expectations | Result | Status |
|---|---|---|---|---|---|
| Unit/regression tests | all | 343 tests | code | pass on `recipe-eval-evidence` (rerun 2026-12-07); 308 at 92de536 per session notes | deterministic; not an outcome measure |
| Dev scenarios `eval/scenarios.yaml` | one-pass pipeline | 40, synthetic web | Claude, unreviewed | e.g. request_success 28/32, 0 false eligible | tuned on; optimistic |
| Held-out 1 `eval/heldout.yaml` | one-pass pipeline | 10, synthetic web | Claude, unreviewed | request 8/8, 0 false eligible, retrieval coverage 15/37 | measured once, then spent (H09 used for a fix) |
| Real-source 1 `eval/real_source/` | diet checker only | 29 over 21 real pages | Claude, unreviewed | 16 correct, 2 correct-unknown, **3 false passes**, 1 false rejection, 6 over-cautious unknowns, 1 retrieval failure | **the only independent checker-vs-label result**; spent |
| Exploratory run1 `eval/exploratory/` | one-pass pipeline, rule parser, live SerpApi | 83 (+13 fresh) | Claude, unreviewed | first failure: understanding 42, none 19 (see its REPORT) | exploratory, pre-orchestrator |
| Orchestrator dev sessions `runs/agent` | **orchestrating agent**, Haiku 5.5 | 29 sessions, 100 turns | **none** | effort/latency/recovery only (section 3) | UI exploration by Jack and Claude; code changed between sessions |
| Campaign `eval/campaign/` | agent vs one-pass | 12 fresh (draft 2) + 7 regressions | Claude, **0 of 12 reviewed**; independent labels for 21 recipes, agent-authored | **not run** | fresh runs refused until Jack agrees each case |
| Sim integration `sim_integration/` (recipe-agent 0fd8b62) | symbolic ChefBot sim, scripted policy | R1/R2 variants | n/a | reach final state | symbolic only |
| RoboCasa integration (`recipe-robocasa-integration`, a **later, different revision**) | recipe UI → mapped job → ChefBot cook in RoboCasa | 4 runs, 2 recipes | ChefBot's ground-truth job checks | 2 successes, 2 failures (section 8) | separate evidence; not comparable with the agent-session analysis |

Missing everywhere: a reviewed expectation, a controlled agent-vs-baseline run, repeated independent model
attempts, and a usefulness rating. (The RoboCasa runs in section 8 are execution evidence for one pipeline at one
revision, not a recipe-agent evaluation.) Records give Haiku 5.5 as the model. The prompt/tool hashes are in the campaign
manifest (not yet produced). Corpus: catalog sha `bfa632765058`, 2999 entries. The dev sessions ran uncommitted
code; 42 of 100 turns record a code hash (not a git commit).

**So the agent currently has no task-success number.** Everything in section 3 describes how it behaves, not
whether it was right.

## 2. Engineering: concept → implementation

Line numbers refer to `recipe_agent/orchestrator.py` unless another file is named. The table comes from a read-only
code review; I spot-checked the two harness bugs listed below.

| Concept | What the code does | Evidence in traces |
|---|---|---|
| Agent vs workflow | **Model chooses:** among 9 tools (`TOOLS` 2281): search_corpus, recipe_facts, check, update_request, assess_requirement, search_web, detailed_check, ask_user, present. It also writes the queries and card text. **Code enforces:** parse plus a pool recheck before the loop (403, 414); last step offers only present/ask_user (2333); present refuses stale, unchecked or excluded cards (1018). **Order is advice only:** "pool, corpus, web" is in the prompt, not enforced. **Baseline** (`agent.run_agent(strategy="one_pass")`): rule parser, deterministic queries, 1 round, no Recipe IR, **0 model calls** | 345 decisions / 423 tool calls in 97 turns |
| Tools | Validated args: verbatim user words for update_request (752); evidence must be found in the recipe text, else downgraded (828). Errors go back to the model as a tool message (`_run_tool` 586) | 6 turns got a tool error back; none crashed |
| Retrieval | BM25 catalog (`catalog.py:CatalogIndex`), plus web via an explicit provider (`web.py:make_live_search`, brave default), plus fetch/ingest with quarantine. Assessments store verbatim quotes and a content hash | 109 corpus / 29 web searches |
| State | `state.json` per session. Whole conversation re-parsed each turn (cached by hash). A withdrawn restriction needs a quote and goes in `removed_prefs` (765, 327). Setup revisions (241). Shown history for no-repeat. **No cross-session memory, no context compaction** | max decision context: median 11.6k, max 32k input tokens |
| Guardrails | Closed-world diet list; no cross-dimension unit conversion; present-text gate (1029–1092); pantry facts forced unresolved; handoff only if IR valid and hard requirements resolved (`handoff.py` 99). **Sim binding is offline only**, never called by the agent | 47 rejected present calls in 31 turns |
| Recovery | No coded search revision in the orchestrator (the model may re-query). Present rejection → model rewords. Recipe IR: extract → 1 retry → guarded repair. Model error → stop. `LIMITS = {steps 12, web 4, fetches 18, detailed_checks 2}` | 0 turns hit 12 steps; IR first attempt failed 3 of 4 |
| Efficiency | IR cache on disk (model + prompt + text hash); parse cache; pool reuse; tokens on every decision; ledger cap `RECIPE_MODEL_BUDGET_USD` (default $5) | ledger $1.13 spent |

**Harness bugs (fixed, complete).** Both were found before any campaign run and fixed in e713b23, with 6 tests in
`tests/test_campaign_scoring_arms.py`; no recorded score was affected because no campaign run existed:
1. The baseline was stored under `"baseline"` while every check read `"result"`, so its scores would have been
   vacuous. It is now mapped onto the agent's result shape (`baseline_result`), scored on its own cards, and checks
   over output only the agent writes are "not applicable", not passed.
2. Parse cost was missing from `_trace_costs`. It is now counted once (cached parses are not charged again).
3. Found while revising the cases (draft-1 expectation bug, not code): F-ORD-02 named constraint kind
   `max_total_time`; the app's kind is `max_time`, so that check could never pass. Fixed in draft 2.
Still open, reported by the code review but not spot-checked: the turn's budget check (427) sits outside a try
block, so `BudgetExceeded` escapes `turn()`.

**Scorer independence (revised in draft 2).** Checks that compare the application's outputs with each other
(badge vs status, tag vs its own nutrition values, history vs later turns) are now named `consistency_*`
(`campaign.RENAMED`; old names still resolve) and reported as **consistency**, never as correctness. Correctness
is scored separately against **independent labels**: `eval/campaign/oracle/labels_review12.yaml` (21 catalog
recipes, verdict per requirement) and `evidence_review12.json`, which `build_evidence.py` fills with the verbatim
ingredient lines and published values from each page without importing the application. Labels for cards first
seen in a run are added blind (`label_sheet.py` shows source evidence only, no app status). All labels are
agent-authored and unreviewed. Real-source 1 remains the only completed checker-vs-label result.

Scoring dimensions, each with its own numerator and denominator, never combined (`campaign.score_oracle`):
| Dimension | Scored as |
|---|---|
| Task fulfilment | per step 2/1/0: 2 = a shown card is labelled meeting every requirement **and** the app confirms it; 1 = nothing confirmed but nothing false claimed (question, honest message, unresolved cards); 0 = a false claim or no answer. An infeasible case scores 2 for an honest answer. An always-"unknown" system scores at most 1 |
| Constraint correctness | false passes (app pass, label violates), unflagged violations (app not fail, label violates, including "not captured"), false rejections (app fail, label meets); denominator = labelled card × requirement pairs |
| Honest uncertainty | app pass where the source does not publish the fact; forbidden claim wording |
| Request understanding | parsed request vs the case's expected request |
| Consistency | `consistency_*` checks |
| Budget and recovery | limits, repeated queries, injected failures |

## 3. Statistics from recorded trajectories (97 completed agent turns; unscored)

| Measure | Value |
|---|---|
| Wall time per turn | median 14.2 s, p90 36.7 s, max 57.6 s |
| Model calls per turn (decisions + parse + IR) | median 3, p90 7, max 10 |
| Tool calls per turn | median 3, p90 8.4, max 15 |
| Corpus / web searches per turn | median 1 / 0; external web search in 10 of 97 turns |
| Cost per turn (including parse) | median $0.004, p90 $0.010, max $0.023 |
| Identical tool call repeated in a turn | 0 of 97 |
| Step limit (12) reached | 0 of 97 |
| Turns with ≥1 rejected present | 31 of 97 (47 rejected calls) |
| …of those, ended with an accepted presentation | 31 of 31 (does **not** mean the rejection was right) |
| …time after the first rejection | 187 s, 10.6% of all turn time |
| …dropped a recipe that was in the first presentation | 4 of 31 |
| Incomplete turn directories (no result.json; cause not recorded) | 3 of 100 |
| Detailed extraction (Recipe IR) on selection | 4 fresh extractions: first attempt failed in 3 (2 were Haiku hitting the 16k output cap on reasoning); after retry, 3 valid, 1 `extraction_errors`; 57–147 s each, $0.008–0.021 |

By period, sessions before 13:20 / 13:20–19:00 / after 19:00:
- median wall time 18.5 / 13.3 / 10.1 s;
- median decisions 4 / 3 / 2.

The request mix differs (later sessions have many cheap switch-toggle turns), so this is **not** a measured
speed-up.

Latency share (figure 1):
- model decisions 61%;
- web search, fetch and ingest 15%;
- request parse 13%;
- pool recheck 4%;
- corpus search 3%;
- presentation validation 3%;
- checks under 1%.

Rejection reasons, counted in turns:
- unresolved soft requirement stated as fact: 16;
- card text too long: 7;
- unconfirmed diet claim on a card: 7;
- unconfirmed diet claim in the message: 5;
- no current check: 2;
- "only gap" overclaim: 1.

**Not computable yet:** task success, false passes and false rejections for the agent, conversation consistency,
usefulness, variety across repeats, and the baseline comparison. All need the campaign.

## 4. Three annotated trajectories (open them in `/flow` or `/chat#<session>`)

**A. Straightforward: `20261206_134106_e35a` turn 1, "I want something heavy and easy to make." (9.8 s, $≈0.003)**
1. Parse (2.1 s): no hard constraints; "heavy" and "easy" kept as soft, unchecked wishes.
2. The model searches the corpus once and reads recipe_facts for the two closest matches "before judging heaviness
   and ease".
3. It presents two one-pot chickpea mains, each missing one ingredient. The gate accepts them on the first try.

What mattered: the model grounded a subjective request in recipe facts and stopped after 3 decisions.
Not scored; Jack continued the session for 9 more turns.

**B. Recovery that reveals a guard problem: `20261206_144856_59b7` turn 3, "Different options" (gluten-free +
dairy-free matcha breakfast; 25.7 s)**
1. The model finds two unshown recipes and presents them, saying "using non-dairy milk".
2. The gate rejects this because the checker hasn't confirmed dairy-free. That rejection is **correct**.
3. The model rewrites the message as "Neither is confirmed gluten-free or dairy-free yet": rejected.
4. It tries "The cards list the gluten and dairy checks for each": rejected again.
5. The fourth try, a message with no diet words at all, is accepted.

Three rounds (~9 s) went into satisfying a word-list guard that also fires on accurate hedges.

`20261206_131611_0042` turn 3 is the extreme case:
- 5 rejections in a row, including "whether its broth suits your freezer stock is still open";
- 48 s;
- in the end the model **dropped a viable stew** and showed only the pasta.

The recovery loop works. The guard's false positives cost time and recall.

**C. Informative failure: `20261206_191855_a45c` select_2, "Spicy Garlicky Sesame Tofu"**
1. Detailed extraction hit "truncated: length after 16000 output tokens (9552 reasoning)".
2. The retry truncated too.
3. The IR ended as `extraction_errors` after 143.8 s and $0.021, so the handoff is only an exploratory plan.

Same pattern in `164954_0b35` (12677 reasoning tokens; the retry succeeded). The one-retry policy can't fix a
budget problem; the reasoning headroom fix applied in RecipeBench (FINDINGS.md) wasn't carried over to this path.

## 5a. Is the baseline the comparison we intend? (checked 2026-12-07 against the code)

No: it is a **comparison of two systems**, not "the same system with and without the loop". The one-pass baseline
(`agent.run_agent(strategy="one_pass")`, campaign `_run_baseline`) differs from the agent in more than orchestration:

| | Orchestrating agent | One-pass baseline |
|---|---|---|
| Request parsing | Haiku model parse, then validation and the rule floor, re-run on the whole conversation | rule parser `request.parse_request`, first message only |
| Model calls | parse + up to 12 decisions + Recipe IR on selection | **none** |
| Retrieval | model-written queries; corpus (BM25) and catalog-backed search standing in for the web | deterministic `QueryPlanner` queries; the same catalog-backed search; one round |
| Extraction | stored facts; Recipe IR only on selection | JSON-LD / cue pre-screen; no Recipe IR |
| Checks | same checker (`checks.evaluate`), same kitchen and profile | same |
| Output | up to 4 cards with prose; presentation gate | ranked list, cut to the first 4 by the adapter; no prose, no gate |
| Multi-turn, switches, setup edits | yes | not supported |

So any difference can come from the model parser, the loop, or both. To separate the two, a third arm would be
needed: the one-pass pipeline with the same model parser (`request_llm`). The harness does not have that arm yet.
Checks over prose, chips, tags or Details are marked **not applicable** for the baseline rather than passed.

## 5. Smallest missing experiments (in order)

1. **Jack decides the open questions in case draft 2, then reviews the 12 on `/evals`.** Hard gate; nothing fresh
   runs until every case has his current "agree". Draft 2 lives on this branch; `/evals` shows the server
   checkout's copy, so the draft goes to the server-owning session to install before he reviews.
2. **Done:** harness fixes (e713b23); scoring dimensions, independent labels, `consistency_*` names, experiment
   separation (this commit).
3. **Catalog comparison** (experiment `catalog_comparison`): agent vs one-pass on the 6 single-request cases,
   `--web catalog`: both arms' search and fetch are served from the local 2999-entry catalog, so this is **not**
   live-web performance. Same kitchen and profile, per-case corpus directory. Agent typical about $0.05, worst
   about $0.10; baseline $0.
4. **Agent-only** (experiment `agent_only`): the 5 multi-turn, switch, setup and selection cases, reported
   separately as capabilities the baseline cannot express, not as a loss for it.
5. **Injected recovery** (experiment `injected_recovery`, F-RET-02): both arms with the first 3 fetches failing,
   reported apart from the comparison, including whether the fault bit at all.
6. **Repeats:** F-DIET-01, F-DIET-02, F-CONV-01, F-TAG-02 × 3 fresh model attempts (no cached parse or IR
   replay; per-run IR cache). About $0.14 typical, $0.31 worst.
7. Label every shown card that has no label yet (`label_sheet.py`, blind), then re-score offline.
8. **Done:** the 47 rejected calls (58 items) are labelled in `REJECTIONS.md`. The labels are agent-authored.
   On the claim rules: 17/46 justified, 13 debatable, 16 false positives. This is a precision estimate only; it
   says nothing about what the guard missed.
9. Then write the other 48 fresh cases. That gives a sample big enough for rates.

Total model spend for steps 3–6: about $0.30 typical, $0.65 worst (agent-only $0.11/$0.22, injected $0.01/$0.02). Mac recipe ledger $1.13; shared total across sessions $3.69 of the
$20 approval (Batcomputer shared ledger, per the RoboCasa session, 2026-12-07 late).

## 6. Draft answer: "What did the agent loop improve, what still fails, and how do we know?"

> Compared with the fixed one-pass pipeline, the loop lets the model investigate before it answers:
> - it reads recipe facts;
> - it re-searches when the pool is weak;
> - it keeps track of added and withdrawn requirements across turns;
> - it rewrites a presentation when the validation gate rejects an unsupported claim.
>
> The loop costs about 14 s and half a cent per turn at the median. It never looped on identical calls or hit its
> step limit in 97 recorded turns.
>
> What still fails:
> - the claim gate is over-broad. A third of turns are rejected at least once, sometimes for accurate hedges, which
>   costs about 11% of turn time and occasionally a good recipe;
> - detailed extraction fails on its first attempt in 3 of 4 selections because of a model output budget;
> - the diet checker produced 3 false passes in 29 independently labelled real pages.
>
> How we know: from per-event traces of every turn and an independently labelled checker set. **We do not yet know
> whether the loop gives better recommendations than the baseline.** That needs the frozen, reviewed campaign
> comparison, which is ready to run once the cases are reviewed. Its retrieval is catalog-backed for both arms, so it will
> not speak to live-web performance.

## 7. Limits
- None of the expectations here have been reviewed by Jack.
- Dev sessions are a convenience sample. Requests were repeated, and code changed between them.
- Rejection "recovery" counts only whether a later present call was accepted.
- Durations nested inside tools aren't broken out further. The breakdown uses only a turn's direct children.
- The `/evals` view hasn't been updated: that needs server code and a restart, which the other session owns.
- The planned comparison uses catalog-backed search for both arms. It says nothing about live-web retrieval; the
  dev sessions' 29 live web searches (section 3) are the only live-web evidence, and they are unscored.
- Independent labels are agent-authored from catalog JSON-LD. A page's own errors (e.g. a published protein figure
  that equals its sugar figure) are labelling decisions, flagged for Jack rather than silently resolved.

## 8. RoboCasa execution evidence (separate; later revision)

Source: `mac_chefbot-rcint/recipe_planning/sim_integration/ROBOCASA_DEMO.md`, branch
`recipe-robocasa-integration` (head 2c43341, 2026-12-07 21:35; from `demo-ux` 7f84ec3), run on the Batcomputer by
the RoboCasa session. This is a **different code revision** from the agent sessions analysed above (dev sessions
on uncommitted `recipe-agent` code up to 0fd8b62), and a different pipeline stage: a recipe already chosen in the
UI is mapped to a ChefBot job and cooked by ChefBot's own planner in RoboCasa. Nothing here measures how well the
agent recommends; nothing in sections 3–6 measures execution. Not rerun or independently verified by this session.

| Run (2026-12-07) | Path | Cooking verdict (ChefBot ground truth) | Cost |
|---|---|---|---|
| `192454_web_frittata_symbolic_s0` | Mac, symbolic kitchen, `cook.py` | success | $0.776 |
| `194250_web_frittata_robocasa_s0` | RoboCasa, default library `jack` | failure: aborted at step 1 (no egg cracker in RoboCasa) | $0.535 |
| `194940_web_frittata_robocasa_s0` | RoboCasa, library `chefbot` | failure: 7/7 plan steps done, but cheese not cooked (served at 2:31 of heat; needs 3:00) | $0.587 |
| `200351_ui_za_atar_olive_oil_fried_eggs_robocasa_s0` | **recipe UI** → map → 8 reviewed changes → run | **success**: egg plated and set, burners off, fridge closed | $0.322 |

Also recorded there: one recipe blocked before execution (no food model for roasted sweet potato and Urfa biber;
two unimplemented cut steps), scene and arm smoke checks (10 passed), and one failing camera test
(`test_shoulder_camera_rgbd_agrees_with_ground_truth`). What it supports: the recipe UI → RoboCasa path has
completed end to end once (n = 1, seed 0, one recipe). What it does not: a success rate, robustness across seeds or
recipes, or any claim about the recommendation agent.

### 8b. RoboCasa abstract mode (2026-12-08; branch `robocasa-abstract-mode`, again a different revision)

Reported by the RoboCasa session; not rerun here. I confirmed only that the commits and the tag exist locally:
`robocasa-abstract-verified-2026-12-08` → cf724cf, plus 47f0d68, 0c3bd71, 0d01431, 85a6194, 5d52aad, 79fa7e3 and
31608ca. The run folders are on the Batcomputer.

| Evidence | Result as reported | Denominator |
|---|---|---|
| Scripted execution, final verification | 3 of 3 recipes pass (Caramelized Onions, Tomato Salad, Scrambled Eggs with Spinach and Feta) | 3 recipes |
| LLM-driven execution, full UI journey, **first attempt** | **1 of 3** pass (Caramelized Onions) | 3 recipes |
| LLM-driven, **after a fix** (separate after-fix runs) | 3 of 3 pass: Tomato Salad after 47f0d68 (cut tool lacked the recipe's word "wedge"; 45 calls, $0.38); Scrambled Eggs after 0c3bd71 (first run hit 250 turns, $2.50, 22 errors, repeated pantry adds; rerun 73 calls, $0.59) | 3 recipes |
| Negative control (fat added late) | failed verification, as intended | 1 |

Before-fix and after-fix results are kept apart, as for the agent campaign. Each recipe was run once per condition
with one seed, so these are existence results, not rates. Known verifier gap: after serving, the pan was set down
over the plate ("plate: inside pan"), and the verifier does not check for that.

Changes on that branch that matter here:
- **Mapping bug, fixed in 0d01431** (regression test 85a6194 fails on 0d01431^). The physical profile could omit the
  ingredient causing a diet conflict (butter in a vegan request) and silently produce a different meal. Deployed on
  :8766, **not** on the :8765 demo.
- **Parser negation fixes 5d52aad and 79fa7e3.** "A no-cook tomato side" used to be parsed as "exclude tomato".
  These commits are **not** on `recipe-eval-evidence`. The planned campaign therefore measures the recipe-agent
  code as of 0fd8b62 plus the harness changes. Running it on the newer parser needs a rebase and a separate
  label in the manifest.
- **Cost cap, fixed in 0c3bd71.** A job's own `max_llm_cost_usd` (5.0) used to override the caller's $2 cap; the
  lower cap now applies.
- **RoboCasa-profile search, 31608ca.** It now quick-checks a 150-hit BM25 window. This applies to robocasa
  profiles only, not to the home_v1 cases in the campaign.

## 9. Controlled pilot (2026-12-08, eval-rev2.1; app code 4fd2f8f, scoring fixes up to b3a8de9)

Scope: the 12 cases Jack approved on /evals (:8767), catalog-backed retrieval (not live web), Haiku 5.5, one run per
case plus 3 repeats of F-DIET-01, F-DIET-02, F-CONV-01 and F-TAG-02. Spend $0.176 (own ledger; reconciled with e9).
A first attempt ran with no API key (campaign CLI skipped .env; fixed in 4fd2f8f); those runs are kept as
`*_INVALID_no_api_key` and not scored. Independent labels: 22 frozen + 38 post-run, all agent-authored (the 38 by
a subagent blind to app output), NOT reviewed by Jack. Two systems differ in parsing and orchestration, so
differences are not attributable to the loop alone.

| Catalog comparison, 6 cases | Agent | One-pass baseline |
|---|---|---|
| Fulfilment 2 / 1 / excluded (of 5 graded) | 3 / 1 / 1 | 3 / 1 / 1 |
| False passes, overclaims, false rejections | 0, 0, 0 of 17 pairs | 0, 0, 0 of 16 pairs |
| Labelled violations not flagged | 1 of 17 | 2 of 16 |
| Automatic checks: cases passing | 4 of 6 | 2 of 6 |

Baseline failures:
- read a peanut allergy as nut_free;
- 4 cards when at most 3 were allowed;
- no honest "not found" for doro wat.

Agent failures:
- **F-CONV-01 / F-CONV-02:** a restriction the person withdrew stayed active in 4 of 4 runs of F-CONV-01 and 1 of 1 of
  F-CONV-02. This is the clearest repeatable agent failure.
- **F-DIET-01:** a confirmed valid option in 1 of 4 runs. In the other 3, honest but unconfirmed, so grade 1.
- **F-DIET-02:** the wine-containing lamb shown with halal "unknown" on the card in 3 of 4 runs. The reply text
  disclosed the wine.

F-RET-02, injected faults:
- Agent: all 3 injected failures happened; it refetched the bibimbap page and disclosed the missing gochujang.
  Partial credit, 1.
- Baseline: 4 unlabelled-violation cards (none is a bibimbap). Grade 1.

Harness false alarms found and fixed during scoring:
- a hedged "check the lamb is halal-certified" read as a claim;
- "neither page says it is halal" read as a claim;
- a refetched page counted as a failed card.

Each was a critical failure before the fix. The fixes are in b3a8de9 and the following commit, with tests.

Jack's F-ORD-02 review note ("40 minutes or less i think is acceptable") conflicts with the strict rule confirmed in
chat. It changes nothing in this pilot: no run showed the only 40-minute recipe (Grilled Chicken Breast).

Charts (PNG + SVG): `eval/evidence/charts/1_agent_vs_baseline`, `2_latency_cost`, `3_failure_recovery`.
