# Testing the recipe agent UI yourself (about 20 minutes)

Mac only. Nothing here touches the robot. Model calls cost money only when you choose **Extraction: model**
(about $0.01–0.03 per run; the budget box caps it).

## Start

```bash
cd ~/Documents/Stanford/cs329z-engineering-ai-agents/FINAL_PROJECT/Claude_Code/mac_chefbot-recipe/recipe_planning
~/.venvs/recipe_agent/bin/python -m recipe_agent serve --port 8765
# open http://127.0.0.1:8765
```
(If Claude's server is already on 8765, either use it or pick `--port 8766`.)

## Three pages

- **http://127.0.0.1:8765/app — user view.** Type any question (or tap an example), pick the kitchen and who cooks.
  Recipes come from the **local catalog**: about 600 real recipes from 6 sites, with photos and links to the
  original page, checked offline in about a second. Use "Refine" for follow-ups, "show recipes that don't fit" to see
  rejections, "Look at more recipes" to check more, "Trace" on a card for the full evidence, and "Save this run as a
  test case" to record what you expected (stored with you as the author).
- **http://127.0.0.1:8765/ — trace view.** Every input, query, check and trace event, plus scenarios and kitchen editing.
- **http://127.0.0.1:8765/review — parser cases.** The 24 requests for the parser experiment as a table. Agree or
  disagree (with a note) per case; nothing runs until all are agreed and you approve the spend.

Expect many "Can't confirm" badges: the diet check only passes foods on a reviewed list, and the small fixture
kitchens are missing many ingredients. `eval/POLICY_PROPOSAL_known_foods.md` lists the list additions for you to decide.

## Things to try (write down what you expected BEFORE you look at the result)

1. **Fixture run (free, offline).** Sources = fixture, extraction = deterministic. Ask something of your own, for
   example "vegetarian dinner for two, no mushrooms". Check: the request read-back, the outcome bar (Why line,
   feasible / confirmed infeasible / unresolved / extraction failure / retrieval failure), and each card's reasons.
2. **Real pages (supplied-URL mode).** Sources = URLs, paste 2–4 recipe URLs. Run once with deterministic, then
   once with model extraction. Check that a blocked page (cookieandkate gives 403) appears as a *retrieval failure*,
   not as "no recipe fits".
3. **Profiles.** Switch home_cook ↔ chefbot_real on the same run (Recheck). A person should be able to do most
   steps; the real robot should almost never be eligible. A nonsense instruction must stay *unknown* for a person.
4. **Scenarios (purple panel).** Try "fully stocked", "one missing", "missing equipment", "random kitchen".
   Check that SIMULATED INPUTS is shown and that the label changes for the reason the scenario says, not because a
   diet rule was dropped.
5. **Stale guard.** Edit the kitchen after a run, then Select: the handoff must be BLOCKED until you Recheck.
6. **Save a case.** On any run whose result you disagree with (or agree with), click Save case, choose
   **Expectation written by: Jack**, and write the status/labels you expect. Failing cases are kept on purpose.
   Replay all cases offline with `python -m recipe_agent cases`: your cases are reported in their own group.

## Your expectations stay yours

- Cases you save with author **jack** are never edited by Claude. If one fails, the agent changes or the case stays
  failing.
- Claude's labels are all marked `label_by: claude`. To review one, edit `eval/real_source/labels.yaml` and set
  `reviewed_by: jack` (change `expected` if you disagree; add a short `why`). Same for the 24 parser cases in
  `eval/PROPOSAL_parser_and_repeats.md` before that experiment is run.

## What to report back

For each thing that surprised you: what you asked, what you expected, what you saw (a screenshot or the run id
shown in the header), and whether you saved it as a case.

## Web search (SerpApi)
- `SERP_API_KEY` in `Claude_Code/.env` is a **SerpApi** key (serpapi.com, Free Plan: 250 searches/month). Live mode
  picks its provider only from which keys exist: SerpApi, then Brave, then DuckDuckGo. There is no fallback while a
  run is going. If a search fails, the run shows the error and the user view says that nothing from the local
  catalog was substituted.
- The user view shows the active provider and the searches left (from SerpApi's free account endpoint) under the
  source selector. The trace view shows `search provider: serpapi (Google)`, and each search event records the provider and
  SerpApi status. The key is sent only to serpapi.com, is scrubbed from error strings, and is never written to run files.
- Each question uses 1–6 searches (2 queries × up to 3 rounds). Changing kitchen/profile in the user view re-runs and
  spends searches again.

## Roundups, variety, rechecks (2026-12-05)
- Search results are classified first (`recipe_agent/pages.py`): **recipe** (one schema.org Recipe), **roundup**
  ("27 vegetarian soups": ItemList, several Recipe blocks, or a list title with recipe links), **video** (YouTube,
  TikTok, ...: skipped before fetching, reason recorded), **other**. At most 3 roundups per run are expanded into at
  most 4 recipe links each, deduplicated. Each card says "found via list page …". The trace has `roundup` and `skip` events.
- Meal history and variety: `MealRequest.recent_meals` (context only, never a constraint) and `MealRequest.variety`
  (an explicit "something different" or "anything but X"). A soft variety wish steers ranking (a variety miss) and
  search (`-indian` in the first query). A hard one comes only from explicit wording and fails matching recipes.
  Nothing nutritional is inferred from a cuisine.
- Changing **Kitchen** or **Who cooks** in the user view rechecks the recipes already found (`/api/recheck`, no search,
  no fetch). The status line says so, and the trace records the reuse. Changing the source runs a new search, and so does
  "Search for recipes that fit this kitchen", which appears when a recheck leaves nothing that fits.
- Exploratory suite: `python -m recipe_agent explore interpret|live` (see `eval/exploratory/`). The results are EXPLORATORY,
  kept apart from the review-gated parser cases.
