# One orchestrating agent over the existing tools: who decides what (proposal, 2026-12-06)

Status (2026-12-06 12:40): **implemented** as `recipe_agent/orchestrator.py`, UI at `/chat`, selection also on `/app`.
Tests: `tests/test_orchestrator.py` (11, offline, scripted model). First live browser conversation: session
`runs/agent/20261206_123131_5b96` (3 turns + one selection, Haiku, $0.055 total incl. a $0.018 Recipe IR).
Enforced since the first live runs: an agent-added requirement that duplicates one already in the request is refused
(use its id); every tool call carries a required `reason` (the decision log); a card's "why" may not state an
unresolved requirement as fact (hedge it or assess it with verbatim evidence); step limit 12.
Known gaps: reloading `/chat` does not restore the conversation display (state is on disk); "different options"
can still repeat one earlier card (it says so); no eval set or Sonnet comparison yet.

Product-quality pass (2026-12-06 13:20), driven by Jack's "heavy and easy" session `20261206_124751_b3d5`:
- Preferences live in a registry with stable ids (`Session._prefs`); each turn's parse merges in by word overlap
  (negation-aware), so a preference is neither duplicated nor lost when the parse rewords or drops it. Removal
  needs the user's withdrawal words.
- Soft subjective preferences can be judged from recipe facts (method "judgment from recipe facts", near-verbatim
  facts incl. time/servings/steps/course); hard ones still need the recipe's own words.
- Search results, the candidate pool and update_request come back already checked; refinements see the pool
  rechecked against the new request (fewer model steps, no web search unless needed).
- "Different options" (DIFFERENT regex on the latest message) makes code refuse recipes shown before.
- Cards: kitchen line and details come only from the checker's structured blockers (`inventory_summary`); "why" is
  one sentence; swaps go in `substitutions` (shown as proposed, unchecked); "only gap" claims in the message are
  refused; requirements shown once above results (`looking_for`); questions are {text, options, kind} with
  Either/Both (preference) or Not sure (fact) plus a typed answer, shared or per recipe.
- Measured on the same 4 turns (browser, Haiku): before 25.4 / 28.2 / 28.5 / 49.0 s; after 11.0 / 11.3 / 12.8 /
  14.7 s (session `20261206_131208_5489`). The corpus was warmer for the after-run (earlier web discoveries saved).
- `/chat#<session>` redraws a saved conversation.

Switches, correctness fixes and the engineering view (2026-12-06 14:10), journey session `20261206_134106_e35a`:
- Switches (`Session.ctx`, `evaluate_ctx`): ingredients on hand, kitchen equipment, cook/robot abilities, each
  independent; "Free thinking" turns all three off. Off = that dimension is dropped and reads `not_assessed`
  (never pass); with ingredients off the kitchen's label facts are not used either. Explicit words stay checked
  ("no oven" is a request constraint, diets are dietary). A switch change is an action turn (`turn(None, action)`):
  the conversation is kept, the pool is rechecked, and the agent is told to re-present the last shortlist.
  Changes go in `context_log`. Selection keeps the switches: any off gives an exploratory plan
  (`plan_<id>.json`, lists what was not assessed); all on gives a validated handoff (`handoff_<id>.json`).
- Correctness: a pantry fact ("the stock in my freezer") cannot be judged supported from recipe text
  (`is_pantry_fact`). The message and each "why" cannot state a diet as met unless the checker confirmed it on
  every card (`_diet_claim`). "Tonight" without a time limit marks long cooks as alternatives (`timing_note`). An
  "unresolved" call no longer erases an earlier evidence-backed judgment of the same recipe text.
- Structural ingestion errors (`structural_problem`, checked at ingest and at corpus load): a roundup or video page,
  a list-style title on a page with no single Recipe, or a list-style title whose Recipe lists dish names (under
  20% of lines carry a quantity or unit). 5 entries quarantined (`runs/corpus/quarantine.jsonl`); 109 web entries
  kept, none with a list-style title.
- Cards: a concern checklist from structured results only: problem (missing, needs equipment, steps need help),
  check (labels, unknown amounts, unconfirmed hard requirement), tradeoff (long cook, preference not met, proposed
  swap). A concern shared by every card moves above the shortlist. An unjudged soft preference is not listed. Each
  concern links to the check event that produced it (`/flow#sid/turn/event`). Details show ingredients, the page's
  own nutrition with its serving basis and source (never computed), restriction checks, equipment and steps; no IR.
- Trace events carry `meta` {kind user|llm|code|external|cache, fn, cause, children, outcome, cards}. Checks
  are batched into one `check` event per tool or pool recheck, timed by time spent in the checker. Web search,
  fetch, ingest, cache hits and each Recipe IR call (extract / retry / repair) are separate events.
  `/flow` has a system map (code components; arrows are *possible* relationships, outlined = ran) and a run map
  (lanes by kind, cause edges, dashed edges for work inside a tool, red rejected→retry edges, optional
  data-dependency edges, a detail panel, step/replay, links back to the chat cards).
- Journey timings (warm corpus, Haiku): first message 9.8 s; Free thinking 6.5 s; vegetarian 12.7 s; gluten-free
  23.7 s (1 web search, 6 fetches); different options 24.0 s (1 search, 9 fetches); ingredients on 10.0 s; off
  7.4 s; all on 5.7 s; exploratory plan 131.3 s (Recipe IR: the first extract was truncated at 16,000 output
  tokens and the retry succeeded, $0.0195); validated plan 0.1 s (IR reused). Switch turns are fast for two reasons,
  reported separately: orchestration (the pool is rechecked in code before the model, then 1 model step and no
  search) and caching (the parse is reused because the conversation is unchanged, saving the 2–4 s model parse).
  Session model cost: $0.038.

Original proposal below.

## Decisions fixed in code today, and who would own them

| # | Decision | Fixed in code today | Proposed owner |
|---|---|---|---|
| 1 | What the request means | `parsing.parse_conversation`: model parse into a closed vocabulary, then `validate` and the rule `floor` | **Code, unchanged.** The parse is the agent's first tool result; deterministic validation stays |
| 2 | What to do with a requirement outside the vocabulary ("one pot", "not spicy", "light", "comfort food") | a hard one becomes a **blocking question before any search** (`agent.run_agent`); a soft one becomes an unchecked tag | **Agent.** It may investigate (search, read recipe facts), proceed and report what it could and couldn't verify, or ask. Nothing is dropped: every unsupported item must appear in the final answer as verified, unverified, or asked about |
| 3 | Whether to ask the user something | blocking gate in `run_agent`; template questions | **Agent**, through an `ask_user` tool. The code still requires a question when the parse found a contradiction |
| 4 | Where to look first | the UI's mode dropdown; every run searches | **Agent.** Corpus first; web when the corpus options match poorly, judged from the evidence, not only from a count |
| 5 | Query wording and revisions | `QueryPlanner.initial` / `revise` (term lists, `-exclusions` derived from blockers) | **Agent** writes its own queries. The planner's revisions can be offered as suggestions |
| 6 | When the evidence is enough | counters in `run_agent`: enough eligible, fetch budget, cost, no progress, last round, wall time | **Agent** decides "enough"; **code** keeps every budget as a hard ceiling (steps, searches, fetches, $, seconds) |
| 7 | Which recipes fit hard constraints | `checks.evaluate` / `_finish` labels | **Code, unchanged, and binding.** The agent can't relabel or override a check |
| 8 | How well a recipe fits the preferences | `checks._preference`: title regex for dish, wish and equipment, plus `_rank`'s fixed ordering | **Agent**, from recipe facts (title, ingredients, cuisine, keywords, time) and the checker's results. No fixed weights |
| 9 | Which recipes to present, and how many | `finalize`: top `max_results` eligible, then up to 5 conditional | **Agent**, through a `present` tool that code validates (below) |
| 10 | Meal history | rule parser infers a soft variety wish; the model prompt keeps history as context; only an explicit "anything but X" is checked (hard) | **Agent** reads the history in context. An explicit instruction is the only thing that overrides; no cuisine penalties and no nutrition inferred from cuisine names. An explicit "anything but X" stays a code check |
| 11 | Which recipes get a detailed (Recipe IR) check | top 3 by rank in each round, plus recovery (`agent._ir_round`) | **Agent** may request it when steps could matter (e.g. "one pot", equipment); otherwise it runs at selection. Results are cached (done) |
| 12 | Roundups, video skips, page parsing, quantities, unit facts | `pages.py`, `extract.py`, `quantities.py` | **Code, unchanged** |
| 13 | Kitchen-conflict notes ("slow cooker" not in the kitchen) | `checks.equipment_conflicts` | **Code** supplies the fact; the **agent** decides how to present it |
| 14 | Selection | user (trace view only) | **User**, unchanged; selection gets added to `/app` |

## Tools the agent gets (thin wrappers over existing code)

| Tool | Wraps | Returns |
|---|---|---|
| `search_corpus(query, exclude?, k)` | `catalog.CatalogSearch` (+ seen-tracking) | ids, titles, short facts, `seen` flag |
| `recipe_facts(ids)` | stored candidate / JSON-LD | ingredients, time, servings, cuisine, keywords, source-reported nutrition, each with its provenance |
| `check(ids)` | `checks.evaluate_with_variants` for the CURRENT request, kitchen and profile | label, dimensions, blockers (the binding result) |
| `search_web(query)` | Brave → fetch → `build_candidate` → `check`; new finds are added to the corpus | same as `search_corpus`, plus check results |
| `detailed_check(id)` | Recipe IR (cached) | steps verified or not, equipment, capability result |
| `ask_user(question)` | — | ends the turn |
| `present(items)` | — | ends the turn; each item is `{id, why, unresolved}` |

**Enforced by code, not the model:**
- `present` rejects any recipe with no `check` result for the current request, or whose label is `excluded`.
- The badge shown is the checker's label; the agent's "why" text sits next to it, never in place of it.
- Every unsupported requirement must be accounted for in the answer.
- Budgets: about 10 agent steps, about 4 web searches, 18 fetches, the model spend cap, and wall time.
- Multi-turn: each new turn re-parses the whole conversation; withdrawn restrictions are not re-applied (the floor
  rules); the agent sees the current parse.

**Trace:** every tool call (arguments, result size, latency, cost) and a one-line decision summary written by the
agent after each result, e.g. "corpus has 2 udon but none spicy; searching the web".

## Evaluation (written before any run; expectations mine, flagged for Jack's review)
- **Unfamiliar requests:** requirements outside the vocabulary, cuisines missing from the corpus (e.g. Indian),
  vague requests.
- **Multi-turn changes:** add, withdraw and replace restrictions; refinements ("less spicy", "different options").
- **Hard-constraint preservation (deterministic):** every presented recipe passes the checker for the final-turn
  constraints; withdrawn ones aren't enforced; nothing excluded is ever presented as fitting.
- **Next-action sensibility:** per case, the acceptable first actions and the unacceptable ones (e.g. "must not ask
  before looking", "must go to the web: the corpus has no Indian recipes"). Scored from the trace.
- **Reported separately:** cost, latency, and tool calls per case.

## Results UI redesign (2026-12-06, from chefbot-ui-handoff/HANDOFF.md)

- The data mapping and its contradictions came first: `recipe_agent/UI_DATA_MAPPING.md` (A1–A18). Nothing in the UI
  is filled from the mockups' placeholder facts.
- Readiness is its own object (`orchestrator.readiness`): request fit, kitchen, equipment and cook/robot, each
  `checked: False` when its switch is off. Plan status is a separate part. "Ready to cook" requires every switch on
  and every check passing (tested). With ingredients off the badge is "Kitchen not checked" and the bar claims
  nothing is missing.
- Nutrition (`nutrition_of`) comes only from the page's JSON-LD (`provenance: "source"`), on the page's serving basis.
  Missing values stay "—". No estimate is made, and there is no "estimated" dot, because no nutrition database is
  connected.
- Swaps:
  - A recipe-named alternative ("or curry powder") is shown as the recipe's own option.
  - An agent swap starts as "Suggested · not checked".
  - "Check this swap" (`Session.check_swap`, `/api/agent/swap`) reruns the binding checker on a single-swap variant
    under that turn's switches. The variant gets no amount. A suggestion with several options is split and every
    option is checked. The swap is usable only if every hard restriction passes and there is exactly one option;
    otherwise the reason is shown as a question.
  - The swap toggle is client-side and covers one swap at a time. It updates the badge and the kitchen bar from
    `readiness_after`. It is not persisted, and the cooking plan is still prepared for the published recipe (the UI
    says so).
- Not built, and shown as unavailable:
  - difficulty (the card shows the step count instead);
  - highlights and allergens;
  - prices and a shopping list;
  - portion recalculation;
  - nutrition estimation;
  - Compare side by side.
- Engineering labels moved off the main surface. One "How these were picked" link per turn opens `/flow`. Client
  errors are logged to `ui_errors.jsonl` and listed in /flow; the user sees a neutral fallback with a Retry button.
- Evidence policy: trace files are never edited. Corrections and annotations live in `runs/agent/<sid>/corrections.jsonl`
  and are applied at read time by `/api/agent/flow`. /flow marks them (✎ corrected, ⓘ annotated) and shows the
  recorded and the shown value side by side. New events carry `meta.code_rev`; older groups say "recorded before
  code-revision tagging".
- Known checker gap (reported, not changed; the checker is Jack-reviewed): a recipe line such as "1 cup water, or
  chicken stock" is not flagged for vegetarian, because the line parser keeps only the first name.

## Recipe tags (2026-12-06, HANDOFF §5a)

- The evidence map came first: `UI_DATA_MAPPING.md` section D. Definitions live in `rules/tag_definitions.yaml`
  (version tags-draft-1, a DRAFT for review). The binding checker and its rule files are unchanged.
- Each tag carries separate fields:
  - `state`: confirmed | unconfirmed | page_says | not_met | fail;
  - `requested`: prefer | require, read from the parsed request;
  - `kitchen`: appliances only;
  - plus `basis`, `definition` and `evidence`.
- A card shows confirmed and page-says tags, plus any requested tag. An unconfirmed property nobody asked about stays
  off the card and appears in the sheet's "Not on the card" list. A failed diet never shows.
- Diet tags:
  - A requested diet uses the binding checker's result for that restriction, so a "?" never satisfies it.
  - An unrequested diet uses the same `diet_verdict` rules on the recipe text only.
  - Diet tags take their request status only from diet constraints. This fixed a bug where a soft dish item made from
    the same sentence downgraded a required diet.
  - DF and NF are labeled "ingredient check only, not an allergen or cross-contact statement". No allergen profile is
    derived.
- Nutrition tags:
  - Thresholds are product definitions (HP ≥ 25 g protein, HF ≥ 8 g fiber, LC ≤ 20 g net carbs, LS ≤ 600 mg sodium),
    applied to the page's published values.
  - A missing serving size, or a value in an unexpected unit, leaves the tag unconfirmed.
- Q:
  - The published totalTime counts as elapsed time.
  - A wait written in the steps is added only when it is clearly outside that total (longer than the total, or the
    time is prep + cook only).
  - An ambiguous case stays unconfirmed. No wait is counted twice.
- OP is "page says" (the title or description says one-pot or one-pan, and the steps name at most one vessel). It is
  never "confirmed" from equipment words, because an unnamed pot can't be ruled out.
- MP and FM are "page says", from the recipe's own description and steps only. KF appears only when asked for. No
  agent-inferred "suggested" tags exist.
- Tapping a tag offers Prefer this / Require this. Either sends a visible chat message, and the parser decides the
  force. A required diet offers no downgrade.
- The card shows 5 tags: requested ones first, then one per family in turn; the overflow opens the sheet. Each tag is
  a button with an `<abbr>` and an aria-label that states its state.
- Older cards get their tags from the details endpoint, computed now with the current rules and the current request.
  The card says "tags computed now".

## Decisions 1–6 (2026-12-06, Jack's brief)

1. **Older cards.** Their tags are computed now with the current tag rules, under that turn's switches. "Asked for"
   comes only from that turn's recorded request (`looking_for` in result.json) and the card's recorded verdicts
   (`asked_from_rows`). With no record, the indicator is omitted. The sheet shows the tag rule version and the card's
   original check version separately.
2. **Nutrition thresholds** stay provisional ChefBot definitions. Net carbs come from a published
   `netCarbohydrateContent`, or from the calculation total carbs − fiber when both are published for the serving
   (shown, with "sugar alcohols not published, not subtracted"). Total carbs alone never counts.
3. **Rule files.** /flow lists every rule file's version and review status, read from its own header. Tests don't
   validate the rules. Review sample: `DIET_RULES_REVIEW_SAMPLE.md` (36 real decisions, with a blank "Your call"
   column). Noticed: `"no-chicken" broth or chicken broth` fails vegetarian, because "chicken" matches inside
   "no-chicken".
4. **Appliance tags** state a recipe fact. Your equipment counts as checked only through the equipment checker
   (slow cooker). Air fryer and pressure cooker are "not modeled". With the equipment switch off the status is
   "not assessed".
5. **Required tags.** A requirement that maps to HP/HF/LC/LS/Q is decided by that tag's check
   (`tag_requirement_status`): confirmed → supported, not met → not_supported, anything else → unresolved. The
   agent's judgment can't override it, and neither can how the tag looks. A requirement stating a different amount
   than the definition stays unresolved. A required item that is not met makes the badge "Doesn't meet a
   requirement", outranking "Buy N". Verified live: "Require this" on HP gave a hard requirement, "Not confirmed" on
   the card without protein data, and "Does not meet" on the two cards under 25 g.
   - Open: the agent doesn't see the tag results, and its message claimed no page published protein, although two do.
6. **Details sheet.**
   - Ingredients come first: every line as published, with flags from the checker's own per-line results (conflicts
     with, check label, not in food list, missing, amount unknown); pantry flags appear only when the switch is on.
     Tapping a flag gives its certainty, the reason and the evidence.
   - A line offering choices lists each choice with its verdict and which choice the check used. Proposed swaps sit
     beside their line, with their status.
   - "Published recipe instructions" come only from the page's `recipeInstructions`, keeping step groups. With none
     saved, the sheet says so and links the original.
   - Opening the sheet makes no model call (ledger unchanged) and runs no Recipe IR.
   - Limitation: diet flags in the sheet use the conversation's current restrictions, as the earlier sheet did.


## 2026-12-06: tag findings for the agent, card-own context, setup controls (item 7)
- **Agent sees tag checks.** Search summaries and `recipe_facts` carry `requirement_checks` (finding, threshold, status):
  "meets it: 26 g", "published but does NOT meet it: 19 g", "cannot be checked: not published". Root cause of the
  earlier false "no protein published": `recipe_facts` read the corpus stub; it now reads the page's Recipe node.
  Live-verified in conversation 20261206_160631_169e (turn 2 reply agrees with the cards).
- **Details use the card's own turn.** `_turn_inputs`: the turn's recorded request, switches and setup revision; no
  record means no restrictions applied (said so), never today's. "Recheck with my current setup" is an explicit
  action (POST /api/agent/recheck), recorded as trace group `recheck_<n>_<cid>`, shown labelled; the card is unchanged.
- **Setup revisions.** `Session.save_setup` validates with the fixture normalizer, appends a revision (earlier kept),
  records trace group `setup_<rev>`, and turns record `setup_rev`. Save mid-conversation = an action turn that rechecks
  the shown recipes first. Missing quantity = amount unknown (null), never invented. Capability profiles are shown
  read-only; chefbot_sim is labelled SIMULATION; no overrides offered.
- **UI.** Three controls (Ingredients / Equipment / Who's cooking) with On/Off + Edit; presets Use my setup / Free
  thinking, "Custom" otherwise; switches never discard the saved setup. Example fixtures moved to "Advanced: load
  example setup"; conversation id only in /flow. New chat carries the saved setup in as the new chat's revision 1.
- Verified live: remove cornstarch -> Buy 12 to Buy 13; Ingredients off -> pantry concerns gone, diet checks and HP
  requirement stay; on -> edited inventory back (22 items); reload keeps revision 1; older card Details say "turn 2's
  request, example setup" and its recheck shows cornstarch Missing.

## 2026-12-06 evening: sheet tabs and conversation history (presentation only)
- Details sheet: two tabs. **Overview** (default) = the original two-column stack (per serving, diet checks, tags |
  to buy, swaps, in your kitchen, concerns). **Ingredients & instructions** = full ingredient list with inline flags,
  diet-concern breakdown bottom-right (grouped by the card's request restrictions; members are existing flags matched by
  constraint id; never "free of"), published steps below. Phone: list, concerns, steps.
- Conversation: each turn is a group; only the latest answered turn is open. "Earlier conversation · N turns" opens
  a bounded panel of previews (turn number + the user's own message or action). Viewing an earlier turn shows its
  original cards; "Back to current options" restores the scroll position. Active requirements (latest turn's
  looking_for) and setup stay above. Deep links /chat#sid/tN/<card> open that turn. Nothing is discarded.
- Server restarted 17:05 after Jack's turn finished (16:58:58): flags now carry `constraint` (verified c1 on the
  updated backend; the previous backend returned None and the UI fell back to name matching).

## Visual direction applied (2026-12-06)
- **Direction:** from DESIGN_AUDIT.md; principles in chefbot-ui-handoff/HANDOFF.md §10.
- **Implementation:** CSS layer `<style id="v2">` in chat.html, on by default; `?design=classic` is the escape hatch. No change to agent logic or data.
- **Jack's adjustments:**
  - phone setup as compact rows (no horizontal scroll);
  - bounded 1/2/3-card widths;
  - plain-language context, with details kept in tooltips;
  - the "See how this worked" header link;
  - a unified photo placeholder, including image load failure;
  - removed the duplicate kitchen-not-checked line;
  - the `.qbox .row` fix, applied globally;
  - focus ring offset on switches.
- **Display-only rounding:** `fmtAmt`.
