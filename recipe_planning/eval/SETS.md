# Evaluation sets and their status

| set | file | role | status (2026-12-05) |
|---|---|---|---|
| dev | `scenarios.yaml` | tuning; synthetic fixture web | used for development: numbers are optimistic |
| held-out 1 | `heldout.yaml` | independent check, synthetic web | **measured once** (`results_heldout/20261205_162855`, preserved). H09 was then used for a fix -> regression. Spent: not independent any more |
| real-source 1 | `real_source/labels.yaml` | independent check on 21 real pages, dietary verdict | **measured once** (`real_source/results/20261205_171900`, preserved: 3 false passes, 1 false rejection). R03, R05, R07, R26 were then used for fixes -> regression. Post-fix run in `real_source/results_postfix/` is NOT independent |
| regression | `regression.yaml` | every case used to fix a bug, with its guard test | grows; never counted as independent |
| manual cases | `manual_cases/` | UI exploration; expectation author recorded (jack / claude) | replay with `python -m recipe_agent cases`; Jack's expectations are never edited by Claude |

**Next independent evaluation:** fresh cases only (a real-source 2 set of new pages and new requests, labels written
before the run, ideally by Jack or reviewed by him). Do not reuse anything above.

Who labelled what: dev, held-out 1 and real-source 1 labels were all written by Claude; none has been reviewed by
Jack yet (`reviewed_by: null` in real-source 1).
