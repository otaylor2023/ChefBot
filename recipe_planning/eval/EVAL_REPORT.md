# Recipe agent: evaluation report (2026-12-05)

All numbers come from `python -m recipe_agent eval`. Inputs are deterministic and offline: a **synthetic** fixture
web (22 hand-written pages on the `.test` TLD, including blocked, malformed, duplicate and hostile pages) and
hand-written kitchens. Extraction is the deterministic cue pre-screen. No model was called. These numbers are
repository-internal and say nothing about live sites or LLM extraction quality.

**How the labels were made.** Claude wrote the labels by hand from the fixture contents, before running the
evaluator. Claude also wrote the diet rules the checker uses, so check-layer agreement shows the code is consistent
with that hand derivation, not that the dietary judgements are correct in the real world. Jack should review
`eval/scenarios.yaml`, `eval/heldout.yaml` and `recipe_agent/rules/diet_rules.yaml`.

**Development and held-out split.** I tuned the loop's revision heuristics while looking at the 40 dev scenarios, so
the dev end-to-end numbers are optimistic. The 10 held-out scenarios (a new kitchen and new phrasings) were written
after that tuning and run once. One harness bug was fixed before that single run (the evaluator ignored the file's
default kitchen); it was a harness bug, not agent tuning. Held-out H09 then exposed a parser bug, which I fixed
afterwards. Both the pre-fix (measured) and post-fix held-out tables are below.

## Dev set (40 scenarios): `eval/results/20261205_162923/`
### Request interpretation

- expected constraints recovered (kind, value, force): 63/63
- scenarios fully parsed: 40/40

### Check layer (every page x every scenario, retrieval removed)

- scenario-page pairs: 798
- false eligible: **0**   false rejected: **0** (by blocking dimension: {})
- labeled non-eligible pages with the expected label: 32/32 (of which needs-clarification: 8/8)

### End to end: one pass vs failure-informed loop, same budget

| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | unneeded abstain | retention | searches | fetches | first failure |
|---|---|---|---|---|---|---|---|---|---|---|
| one_pass/standard | 28/32 | 64/156 | 62/62 | 0 | 8/8 | 4/32 | 40/40 | 45 | 267 | {'ok': 36, 'retrieval': 4} |
| loop/standard | 32/32 | 89/156 | 78/78 | 0 | 8/8 | 0/32 | 40/40 | 146 | 336 | {'ok': 40} |
| one_pass/tight | 24/32 | 34/156 | 34/34 | 0 | 8/8 | 8/32 | 40/40 | 45 | 147 | {'retrieval': 8, 'ok': 32} |
| loop/tight | 29/32 | 61/156 | 59/59 | 0 | 8/8 | 3/32 | 40/40 | 142 | 192 | {'ok': 37, 'retrieval': 3} |

Budgets: standard = 3 rounds / 12 fetches / 8 results per query; tight = 3 rounds / 6 fetches / 4 results per query.
Request success = at least one eligible result when the labeled feasible set is non-empty. Retrieval coverage = feasible pages fetched / feasible pages. Valid top-k = shown results that are in the feasible set.

loop/standard scenarios with no divergence, by layer: {'capability_real': '2/2', 'capability_sim': '2/2', 'clarification': '2/2', 'correction': '1/1', 'dietary': '7/7', 'equipment': '2/2', 'exclusion': '1/1', 'guest_scope': '2/2', 'hard_soft': '2/2', 'hostile_page': '1/1', 'interaction': '7/7', 'inventory': '1/1', 'no_match': '1/1', 'preference': '2/2', 'recovery': '1/1', 'serving_scaling': '3/3', 'time': '2/2', 'unknown_handling': '1/1'}

## Held-out (10 scenarios), measured once: `eval/results_heldout/20261205_162855/`
### Request interpretation

- expected constraints recovered (kind, value, force): 14/15
- scenarios fully parsed: 9/10

### Check layer (every page x every scenario, retrieval removed)

- scenario-page pairs: 189
- false eligible: **1**   false rejected: **0** (by blocking dimension: {})
- labeled non-eligible pages with the expected label: 3/3 (of which needs-clarification: 0/0)

### End to end: one pass vs failure-informed loop, same budget

| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | unneeded abstain | retention | searches | fetches | first failure |
|---|---|---|---|---|---|---|---|---|---|---|
| one_pass/standard | 8/8 | 15/37 | 13/13 | 0 | 2/2 | 0/8 | 10/10 | 9 | 62 | {'ok': 9, 'parse': 1} |
| loop/standard | 8/8 | 15/37 | 15/16 | 1 | 2/2 | 0/8 | 10/10 | 34 | 76 | {'ok': 9, 'parse': 1} |
| one_pass/tight | 8/8 | 10/37 | 10/10 | 0 | 2/2 | 0/8 | 10/10 | 9 | 34 | {'ok': 9, 'parse': 1} |
| loop/tight | 8/8 | 12/37 | 12/13 | 1 | 2/2 | 0/8 | 10/10 | 32 | 42 | {'ok': 9, 'parse': 1} |


### Divergences (first failing stage)

- **H09** (time) "Chicken is a must, and it can't take more than 25 minutes, for two": parse missing [('max_time', '25', 'hard')] | check false eligible ['chicken-pepper-skillet-tamari'] | one_pass/standard: parse | loop/standard: parse | one_pass/tight: parse | loop/tight: parse

## Held-out after the H09 parser fix (no longer held-out): `eval/results_heldout_postfix/20261205_162929/`
| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | unneeded abstain | retention | searches | fetches | first failure |
|---|---|---|---|---|---|---|---|---|---|---|
| one_pass/standard | 8/8 | 15/37 | 13/13 | 0 | 2/2 | 0/8 | 10/10 | 9 | 62 | {'ok': 10} |
| loop/standard | 8/8 | 15/37 | 15/15 | 0 | 2/2 | 0/8 | 10/10 | 34 | 76 | {'ok': 10} |
| one_pass/tight | 8/8 | 10/37 | 10/10 | 0 | 2/2 | 0/8 | 10/10 | 9 | 34 | {'ok': 10} |
| loop/tight | 8/8 | 12/37 | 12/12 | 0 | 2/2 | 0/8 | 10/10 | 32 | 42 | {'ok': 10} |


## Reading the comparison

- **Dev set, same fetch budget.** The failure-informed loop reached at least one eligible recipe in 32/32 scenarios
  that have one. One pass reached 28/32. Under the tight budget the figures are 29/32 and 24/32. Both strategies
  abstained correctly in 8/8 no-match or needs-information scenarios and showed no false-eligible result. The loop
  spends about 3× the searches (146 vs 45), because only fetches are budgeted equally.
- **Held-out.** No success difference (8/8 for both strategies, both budgets), again at about 3.5× the searches.
  The one held-out error was a parse failure ("can't take more than 25 minutes" was missed, so a 30-minute recipe
  became eligible on the loop path). It shows why per-layer reporting matters: the system never understood the
  request, and ranking was not at fault.
- **Conclusion so far.** On this small synthetic web the loop's advantage shows up only on scenarios like the ones it
  was tuned on, and it costs extra searches. A fair claim needs live or larger frozen corpora with a search budget
  as well as a fetch budget, plus repeated runs once an LLM is in the loop.

## Example: S01 (input, output, trace, handoff)

Saved in `eval/example_S01/`: `result.json`, `trace.jsonl`, `handoff_*.json` and `replay.html`. The terminal
output is in `eval/example_S01.txt`. In round 1, no fetched recipe qualified: one was excluded for soy sauce
(the kitchen label says it is not gluten-free), one needed clarification (oyster sauce composition unknown), one was
excluded (egg noodles), and one was missing ingredients (cooked rice, coconut aminos). The diagnosis cites those
blockers, and the revised query excludes soy sauce and oyster sauce and adds the reviewed search hint "tamari". Round 2
finds "Chicken and Pepper Skillet with Tamari", which passes because the kitchen's tamari is labeled gluten-free.
Selecting it against kitchen v2 rechecks it: it stays eligible, and `stale_snapshot: true` is recorded. The handoff
keeps the source wording for every step.

## Coverage of the plan's scenario list

Covered by tests and/or scenarios:
- preference match; mandatory vs preferred protein; quantity shortage; serving scaling; ambiguous units (unknown, or
  converted only through the reviewed density table); whole vs prepared and raw vs cooked
- missing or unavailable equipment; unsupported skill; symbolic vs real profile; compatible and conflicting guest
  restrictions; incomplete composition (unknown)
- no feasible result; duplicate, blocked, malformed and hostile pages; changed snapshot on selection; budget limits
  (rounds, fetches, wall time, cost); corrections

Not covered: live LLM extraction and parsing, repeated runs of model components (pass^k), live search at scale,
budget exhaustion caused by LLM cost.

## Addendum, 2026-12-05 (real model + browser session)

- The diet checker became closed-world after a real page exposed a silent pass (katsuobushi under hard vegetarian).
  Re-running the dev set afterwards gave **identical** numbers (the fixture pages use only recognised foods), so the
  tables above still stand. The fixture web therefore cannot measure this class of error; real pages can.
- First real-model runs (OpenRouter, Claude Haiku 5.5) are recorded in `recipe_agent/README.md`; two are frozen as
  manual regression cases in `eval/manual_cases/` (one passing, one failing on purpose). They are not part of the
  evaluation sets and were not used to tune anything.
