# Proposal (NOT RUN, PENDING Jack's review and spend approval): request parsing and repeated model extraction

## A. Rule parser vs model parser
- **Cases:** `eval/parser_cases/cases.yaml` (24 fresh requests; expected answers by Claude, written before either parser
  saw them). Review them at http://127.0.0.1:8765/review (Agree / Disagree + note). Only your click records a review;
  editing a case afterwards makes its review stale. No test or tool of Claude's parses these 24 before the run.
- **Arms:** rule parser (`request.parse_request`, once); model parser (`request_llm.py`, 3 fresh calls per case);
  merged (rules + model additions via `merge_parsed`, scored from the same calls, no extra spend).
- **Model configuration (frozen):** OpenRouter `anthropic/claude-haiku-5.5`, reasoning effort low, JSON-object output,
  max 6000 tokens, the system prompt in `request_llm.SYSTEM`.
- **Unsupported requirements:** the model lists anything it recognizes but our vocabulary cannot express (halal,
  low-FODMAP, pescatarian, spiciness) as `unsupported`; out-of-vocabulary constraints are converted to unsupported, never
  dropped or guessed. A hard one blocks with a question; a soft one is stated as unchecked. The rule parser now also
  records its unmodeled diets in `MealRequest.unsupported`.
- **Scores (each separately, per arm):** missed hard / soft / force-unclear; invented constraints; hard read as soft
  (dangerous) and soft read as hard; guest-scope mistakes (on hard constraints and unsupported items); unsupported
  missed; unsupported replaced by a checkable proxy (e.g. plain vegetarian for "vegetarian but fish is fine");
  unsupported captured but not blocking; servings; failed parses. **Capture vs downstream support** reported apart:
  "weaker downstream" counts captures the checker can only match as a word (exclude "pork" instead of pork_free).
  **Consistency:** cases with identical output on all 3 repeats, and cases exact on all 3 (pass^3).
- **Freeze:** `python -m recipe_agent parser-eval freeze` refuses unless all 24 cases carry a current "agree" review by
  you; it records hashes of the cases, model config, system prompt, model-parser code, rule-parser code and the scoring
  code. `parser-eval run --approve-spend <usd>` refuses unless those hashes still match and the amount lies between
  the estimate and the $0.50 cap. Raw responses are recorded (git-ignored); `parser-eval score <dir>` re-scores offline.
- **Budget:** 72 calls × ≈ $0.0015 ≈ **$0.11**, about 6 minutes.

## B. Repeated fresh model extraction
- **Design:** 6 captured real pages × 3 fresh extractions (same model and settings as the UI).
- **Measured** (`extract_repeats.compare`, tested offline): ingredient set (name + optional), quantities (IR
  quantity text per ingredient and per-step amounts used), dependencies (step-order edges as verb pairs), unknowns
  (unresolved/ambiguity codes), operations (step verbs), and **final eligibility per profile** (home_cook,
  chefbot_real; same kitchen and request). Each: identical across runs (yes/no) + mean pairwise Jaccard + examples of
  what varied. Schema validity is reported but is not the metric.
- **Status:** the comparison code exists and is tested; the small runner that makes the 18 calls is not written yet
  (it will reuse the UI's extraction path with recording on).
- **Budget:** measured today $0.005–0.013 and 40–60 s per extraction → **$0.15–0.25**, 15–18 minutes.

## Total
≈ **$0.26–0.36**, hard cap $1.00 across both, ~25 minutes. Nothing runs until you review the cases and approve.
