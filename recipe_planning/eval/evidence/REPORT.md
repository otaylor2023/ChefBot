# Recipe agent: evidence inventory and trajectory analysis (2026-12-07)

Owner: evaluation/evidence session. Worktree `mac_chefbot-eval`, branch `recipe-eval-evidence`, made from
`recipe-agent` 0fd8b62. No server restarts, no application-logic edits, no model or search calls. Spend: $0.

Reproduce (from `recipe_planning/`; reads the git-ignored `runs/agent` of the live checkout):
```
python3 -I eval/evidence/analyze.py --runs ../../mac_chefbot-recipe/recipe_planning/runs/agent --out eval/evidence/out
python3 -I eval/evidence/figures.py --out eval/evidence/out
```
Outputs: `out/metrics_dev_sessions.json`, `out/per_turn.{jsonl,csv}`, `out/selections.json`, `out/figures.html`.

## 1. What we can honestly report today

| Evidence | System | Cases | Expectations | Result | Status |
|---|---|---|---|---|---|
| Unit/regression tests | all | 308 tests | code | pass at 92de536 (session notes; not rerun here) | deterministic; not an outcome measure |
| Dev scenarios `eval/scenarios.yaml` | one-pass pipeline | 40, synthetic web | Claude, unreviewed | e.g. request_success 28/32, 0 false eligible | tuned on; optimistic |
| Held-out 1 `eval/heldout.yaml` | one-pass pipeline | 10, synthetic web | Claude, unreviewed | request 8/8, 0 false eligible, retrieval coverage 15/37 | measured once, then spent (H09 used for a fix) |
| Real-source 1 `eval/real_source/` | diet checker only | 29 over 21 real pages | Claude, unreviewed | 16 correct, 2 correct-unknown, **3 false passes**, 1 false rejection, 6 over-cautious unknowns, 1 retrieval failure | **the only independent checker-vs-label result**; spent |
| Exploratory run1 `eval/exploratory/` | one-pass pipeline, rule parser, live SerpApi | 83 (+13 fresh) | Claude, unreviewed | first failure: understanding 42, none 19 (see its REPORT) | exploratory, pre-orchestrator |
| Orchestrator dev sessions `runs/agent` | **orchestrating agent**, Haiku 5.5 | 29 sessions, 100 turns | **none** | effort/latency/recovery only (section 3) | UI exploration by Jack and Claude; code changed between sessions |
| Campaign `eval/campaign/` | agent vs one-pass | 12 fresh + 7 regressions | Claude, **0 of 12 reviewed** | **not run** | fresh runs refused until Jack agrees each case |
| Sim integration `sim_integration/` | symbolic ChefBot sim, scripted policy | R1/R2 variants | n/a | reach final state | symbolic only; **no RoboCasa execution evidence for the agent** |

Missing everywhere: a reviewed expectation, a controlled agent-vs-baseline run, repeated independent model
attempts, and a usefulness rating. Records give Haiku 5.5 as the model. The prompt/tool hashes are in the campaign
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

**Harness bugs found (spot-checked). Both are fixed on this branch in e713b23, with 6 tests in `tests/test_campaign_scoring_arms.py`:**
1. **The baseline would be scored vacuously.** `_run_baseline` stores output under `"baseline"`
   (campaign.py:372), but every check reads `_res()` → `"result"` (campaign.py:439). Baseline card checks would see
   `{}`, and its efficiency would read zero. The comparison needs an adapter before the first run.
2. **Parse cost is missing from `_trace_costs`.** The parse event has no `cost_usd`; the cost is in
   `output.parser.calls`. My analysis adds it back. Also reported by the code review but not spot-checked: the turn's budget check (427) sits outside a try block,
   so `BudgetExceeded` escapes `turn()`.

**Scorer independence.** These campaign checks use the production checker's own outputs:
- `no_false_pass`
- `tag_consistent_with_nutrition`
- `requirement_not_supported_without_evidence`
- `cards_all_status`
- …

They test internal consistency only. No campaign check compares diet or allergen status against independent
per-recipe labels. Real-source 1 is the only such evidence.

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
| Retrieval | model-written queries; corpus (BM25) and catalog-as-web | deterministic `QueryPlanner` queries; catalog-as-web only; one round |
| Extraction | stored facts; Recipe IR only on selection | JSON-LD / cue pre-screen; no Recipe IR |
| Checks | same checker (`checks.evaluate`), same kitchen and profile | same |
| Output | up to 4 cards with prose; presentation gate | ranked list, cut to the first 4 by the adapter; no prose, no gate |
| Multi-turn, switches, setup edits | yes | not supported |

So any difference can come from the model parser, the loop, or both. To separate the two, a third arm would be
needed: the one-pass pipeline with the same model parser (`request_llm`). The harness does not have that arm yet.
Checks over prose, chips, tags or Details are marked **not applicable** for the baseline rather than passed.

## 5. Smallest missing experiments (in order)

1. **Jack reviews the 12 campaign cases on `/evals`.** This is the hard gate. Nothing fresh runs until then. Not
   started.
2. **Fix the baseline scoring adapter (bug 1) and add parse cost (bug 2)** in the campaign harness, with a test.
   These are small edits to `campaign.py`. They are shared code, so I'll make them on this branch only with your OK.
3. **Controlled comparison:** agent vs one-pass on the 7 single-request cases, `--web catalog`, same kitchen and
   profile, per-case corpus directory.
   - Estimate: agent typical $0.13, worst $0.34; baseline $0.
   - The 5 multi-turn, setup and switch cases are agent-only. The baseline can't express them, so report that as
     a capability limit, not a loss.
4. **Repeats:** the 4–5 hardest reviewed cases × 3 fresh model attempts (no cached parse or IR replay; IR cache off
   or per-run). About $0.3–0.5.
5. **Done:** the 47 rejected calls (58 items) are labelled in `REJECTIONS.md`. The labels are agent-authored.
   On the claim rules: 17/46 justified, 13 debatable, 16 false positives. This is a precision estimate only; it
   says nothing about what the guard missed.
6. Then write the other 48 fresh cases from Jack's corrections. That gives a sample big enough for rates.

Total model spend for steps 3–4: under $1. Ledger: $1.13 of the $5 code cap, against Jack's earlier approval of
$20.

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
> comparison, which is ready to run once the cases are reviewed.

## 7. Limits
- None of the expectations here have been reviewed by Jack.
- Dev sessions are a convenience sample. Requests were repeated, and code changed between them.
- Rejection "recovery" counts only whether a later present call was accepted.
- Durations nested inside tools aren't broken out further. The breakdown uses only a turn's direct children.
- The `/evals` view hasn't been updated: that needs server code and a restart, which the other session owns.
