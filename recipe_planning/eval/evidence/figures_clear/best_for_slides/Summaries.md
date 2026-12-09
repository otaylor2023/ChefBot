# Figure summaries

## Answer Quality Across Systems

Best possible answer: Haiku agent 80% · DeepSeek agent 83% · Rule baseline 75%. No false claims from any system.

Share of runs on the cases all three systems support; agents every repeat, baseline one run per case (deterministic). Catalog-backed search. Labels are agent-authored, pending review.

## Failure Modes by System

Both agents retain a withdrawn restriction in every run, traced to an identifier mismatch in the request-update tool.

Share of runs in which each failure was possible (12 reviewed cases). Labels are agent-authored, pending review.

## Answer Guard Precision

29 of 58 rejections justified · 13 debatable · 16 blocked a correct answer.

Rejections from development sessions, each judged against the source recipe page. Labels are agent-authored, pending review.

## Latency and Cost per Turn

Median: Haiku agent 13 s / $0.0042 · DeepSeek agent 26 s / $0.0045 · Rule baseline under 1 s / no cost.

Median per turn. 90th percentile, Haiku agent: 30 s. Developer sessions shown for reference.

## Anatomy of a Guarded Turn

One correct rejection followed by two false positives, adding 9 s to the response.

Request: gluten-free, dairy-free matcha breakfast (developer session, 26 s turn). Quotes are the agent's own wording.

## Success Rate by Case and System

Fully successful runs: Haiku agent 78% · DeepSeek agent 77% · Rule baseline 50%.

Cell = successful runs / total runs (no failed check; best achievable grade where graded). Above the line: 12 reviewed test requests; below: regression tests of earlier fixes; — not run. Labels are agent-authored, pending review.

## Allergy and Dietary Compliance

No unsafe confirmations (0 of 324 checks). Peanut allergy confirmed correctly in 51 of 51 recipes.

Each recipe the agents showed, judged per requirement against the source page; light green = compliant but the card asked the user to check an ingredient; grey = the page does not say (e.g. halal meat sourcing). Labels are agent-authored, pending review.

## Allergy and Dietary Safety

95% of 324 checks safe; no recipe was ever wrongly approved. Every peanut-allergy recipe was correct.

Safe = the card either confirmed compliance correctly or asked the user to check an ingredient; unflagged = a rule-breaking recipe shown without a warning. Haiku and DeepSeek agents pooled. Labels are agent-authored, pending review.
