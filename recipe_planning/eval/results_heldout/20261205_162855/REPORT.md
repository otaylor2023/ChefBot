# Recipe agent evaluation (2026-12-05 16:28)

Scenarios: 10 from `heldout.yaml` over the SYNTHETIC fixture web (hand-labeled; deterministic, no model calls: extraction = cue pre-screen). Repository-internal results, not a claim about live sites.

## Request interpretation

- expected constraints recovered (kind, value, force): 14/15
- scenarios fully parsed: 9/10

## Check layer (every page x every scenario, retrieval removed)

- scenario-page pairs: 189
- false eligible: **1**   false rejected: **0** (by blocking dimension: {})
- labeled non-eligible pages with the expected label: 3/3 (of which needs-clarification: 0/0)

## End to end: one pass vs failure-informed loop, same budget

| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | unneeded abstain | retention | searches | fetches | first failure |
|---|---|---|---|---|---|---|---|---|---|---|
| one_pass/standard | 8/8 | 15/37 | 13/13 | 0 | 2/2 | 0/8 | 10/10 | 9 | 62 | {'ok': 9, 'parse': 1} |
| loop/standard | 8/8 | 15/37 | 15/16 | 1 | 2/2 | 0/8 | 10/10 | 34 | 76 | {'ok': 9, 'parse': 1} |
| one_pass/tight | 8/8 | 10/37 | 10/10 | 0 | 2/2 | 0/8 | 10/10 | 9 | 34 | {'ok': 9, 'parse': 1} |
| loop/tight | 8/8 | 12/37 | 12/13 | 1 | 2/2 | 0/8 | 10/10 | 32 | 42 | {'ok': 9, 'parse': 1} |

Budgets: standard = 3 rounds / 12 fetches / 8 results per query; tight = 3 rounds / 6 fetches / 4 results per query.
Request success = at least one eligible result when the labeled feasible set is non-empty. Retrieval coverage = feasible pages fetched / feasible pages. Valid top-k = shown results that are in the feasible set.

loop/standard scenarios with no divergence, by layer: {'clarification': '1/1', 'dietary': '1/1', 'guest_scope': '1/1', 'hard_soft': '1/1', 'interaction': '3/3', 'no_match': '1/1', 'serving_scaling': '1/1', 'time': '0/1'}

## Divergences (first failing stage)

- **H09** (time) "Chicken is a must, and it can't take more than 25 minutes, for two": parse missing [('max_time', '25', 'hard')] | check false eligible ['chicken-pepper-skillet-tamari'] | one_pass/standard: parse | loop/standard: parse | one_pass/tight: parse | loop/tight: parse
