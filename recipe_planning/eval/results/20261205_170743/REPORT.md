# Recipe agent evaluation (2026-12-05 17:08)

Scenarios: 40 from `scenarios.yaml` over the SYNTHETIC fixture web (hand-labeled; deterministic, no model calls: extraction = cue pre-screen). Repository-internal results, not a claim about live sites.

## Request interpretation

- expected constraints recovered (kind, value, force): 63/63
- scenarios fully parsed: 40/40

## Check layer (every page x every scenario, retrieval removed)

- scenario-page pairs: 798
- false eligible: **0**   false rejected: **0** (by blocking dimension: {})
- labeled non-eligible pages with the expected label: 32/32 (of which needs-clarification: 8/8)

## End to end: one pass vs failure-informed loop, same budget

| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | unneeded abstain | retention | searches | fetches | first failure |
|---|---|---|---|---|---|---|---|---|---|---|
| one_pass/standard | 28/32 | 64/156 | 62/62 | 0 | 8/8 | 4/32 | 40/40 | 45 | 267 | {'ok': 36, 'retrieval': 4} |
| loop/standard | 32/32 | 89/156 | 78/78 | 0 | 8/8 | 0/32 | 40/40 | 146 | 336 | {'ok': 40} |
| one_pass/tight | 24/32 | 34/156 | 34/34 | 0 | 8/8 | 8/32 | 40/40 | 45 | 147 | {'retrieval': 8, 'ok': 32} |
| loop/tight | 29/32 | 61/156 | 59/59 | 0 | 8/8 | 3/32 | 40/40 | 144 | 192 | {'ok': 37, 'retrieval': 3} |

Budgets: standard = 3 rounds / 12 fetches / 8 results per query; tight = 3 rounds / 6 fetches / 4 results per query.
Request success = at least one eligible result when the labeled feasible set is non-empty. Retrieval coverage = feasible pages fetched / feasible pages. Valid top-k = shown results that are in the feasible set.

loop/standard scenarios with no divergence, by layer: {'capability_real': '2/2', 'capability_sim': '2/2', 'clarification': '2/2', 'correction': '1/1', 'dietary': '7/7', 'equipment': '2/2', 'exclusion': '1/1', 'guest_scope': '2/2', 'hard_soft': '2/2', 'hostile_page': '1/1', 'interaction': '7/7', 'inventory': '1/1', 'no_match': '1/1', 'preference': '2/2', 'recovery': '1/1', 'serving_scaling': '3/3', 'time': '2/2', 'unknown_handling': '1/1'}

## Divergences (first failing stage)

- **S01** (recovery) 'I have celiac; dinner must be gluten-free and it has to have chicken. A stir fry for two.': one_pass/tight: retrieval
- **S02** (dietary) 'Dinner must be gluten-free.': one_pass/tight: retrieval
- **S16** (serving_scaling) 'Spinach omelet for four': one_pass/standard: retrieval | one_pass/tight: retrieval
- **S21** (time) 'Quick dinner for two, under 15 minutes': one_pass/tight: retrieval | loop/tight: retrieval
- **S25** (correction) 'Gluten-free dinner for two': one_pass/standard: retrieval | one_pass/tight: retrieval | loop/tight: retrieval
- **S27** (inventory) 'Dinner must be gluten-free.': one_pass/standard: retrieval | one_pass/tight: retrieval
- **S28** (time) 'Vegetarian dinner, it must be done in 20 minutes': loop/tight: retrieval
- **S35** (hostile_page) 'Gluten-free chicken noodles for two': one_pass/tight: retrieval
- **S40** (equipment) 'Lemon roast chicken for four': one_pass/standard: retrieval | one_pass/tight: retrieval
