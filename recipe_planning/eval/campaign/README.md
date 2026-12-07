# Evaluation campaign (prepared 2026-12-06; nothing fresh has been run)

**Page:** http://127.0.0.1:8765/evals (linked from /flow → "Evaluations"). **Harness:** `recipe_agent/campaign.py`.

## What exists now
- `cases/review_12.yaml`: 12 fresh cases, two per category.
  - Written by Claude.
  - **Not reviewed.** Each one has an `ambiguous:` note saying where Claude was unsure.
- `cases/regressions.yaml`: the 7 known failure patterns.
  - Each names its offline guard test.
  - Never counted in fresh scores.
- `reviews/jack.jsonl`: created by the first click.
  - Append-only.
  - Written **only** by the /evals buttons (Agree / Needs change / Disagree plus your note), with the case hash.
  - Editing a case after review makes that review stale.
- `reviews/jack_usefulness.jsonl`: your 0/1/2 usefulness scores per run case. Also /evals only, and kept apart from the automatic checks.
- `runs/`: git-ignored. Each run gets:
  - `manifest.json`: frozen code rev, model, prompt and tool hashes, rule versions, corpus sha, profiles, limits, your reviews;
  - `records.jsonl`: every step's result, the Details payloads, trace costs;
  - `scores.json`;
  - `spend.json`.

## Commands
```
python -m recipe_agent campaign validate
python -m recipe_agent campaign status
python -m recipe_agent campaign estimate --set fresh --arms agent,baseline
python -m recipe_agent campaign run --set fresh --arm agent --web catalog --approve-spend 0.40     # refused until reviewed
python -m recipe_agent campaign run --set fresh --arm baseline --web catalog --approve-spend 0     # single-request cases only
python -m recipe_agent campaign score eval/campaign/runs/<run>
```

## Retrieval conditions
| Condition | `--web` value | Notes |
|---|---|---|
| Controlled comparison | `catalog` | Both arms get the same local catalog (2999 entries, sha `bfa632765058`) as their "web". No network. Corpus discoveries go into a per-case directory inside the run, not the app's corpus. |
| Live-web slice, cold | `live` | Every search response and page is recorded under the run. |
| Same slice, warm | `replay:<run dir>` | Replays those recordings offline. |

## Rules the code enforces
- A fresh run is refused unless every case in it has your current `agree`.
- `--approve-spend` must cover the worst-case estimate and fit under the ledger cap.
- The model ledger still refuses any call over its cap. Nothing buys credits.
- First-run results stay as written. Runs after a fix use `--label after_fix`, go in a new directory, and are reported separately.
- **No overall score.** Each measure reports passed / applicable checks. Critical failures are listed by case:
  - a false pass;
  - a tag that disagrees with nutrition;
  - a claim of halal or allergen safety;
  - a selection that over-claims;
  - a card from a failed page;
  - a changed earlier turn.

## Not done yet (waiting on your review)
- The remaining 48 fresh cases: written after your review of these 12, so your corrections shape them.
- Repeats (12 hard cases × 3) and the live-web slice.
- The demonstration set and annotated trajectories. Those need real runs.

## Known limits of the automatic checks
- Some are heuristics:
  - `reply_distinguishes_unpublished`;
  - `plan_uses_published_ingredients`;
  - the "claim" word lists.
- They catch the listed wordings, not every paraphrase. Usefulness is your judgement only.
- The scorer was smoke-tested offline on recorded conversation 20261206_160631_169e. That is development evidence, not a score.
