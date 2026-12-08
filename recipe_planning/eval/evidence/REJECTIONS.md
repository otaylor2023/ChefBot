# Presentation-gate rejections: were they justified? (agent-authored labels, 2026-12-07)

**Labels by Claude. Jack has not reviewed them.** Data: `rejection_labels.jsonl` (one row per rejected item, with
the rule, the label and a note) and `out/rejections_raw.jsonl` (extracted from `runs/agent/*/turn_*/trace.jsonl`).

**Scope.** These items come from rejected presentations only:
- **Precision:** they can show whether the gate was right to block the text.
- **Recall:** they **cannot** show how many unsupported claims the gate *let through*. Measuring that needs accepted
  cards and messages labelled against page evidence, which is a separate job.
- **Sample:** these are development sessions, not a random sample of use.

The 47 rejected `present` calls contain **58 rejected items** (one call can reject several cards and its message).

| Rule | Justified | Debatable | False positive | Total |
|---|---|---|---|---|
| Unresolved soft requirement stated as fact | 13 | 5 | 9 | 27 |
| Diet claim not confirmed (card or message) | 4 | 8 | 7 | 19 |
| Style: "why" too long / not one sentence | 9 | – | – | 9 |
| Procedural: no current check | 2 | – | – | 2 |
| Policy: "only gap" summary | 1 | – | – | 1 |
| **All** | **29** | **13** | **16** | **58** |

On the claim-content rules (46 items), precision under my labels is:
- justified: **17/46 (37%)**;
- justified or debatable: 30/46 (65%);
- false positive: **16/46 (35%)**.

The false positives fall into three patterns:
1. **Accurate hedges and neutral statements** (9). Examples: "Neither is confirmed gluten-free or dairy-free yet",
   "The cards show the gluten-free check for each one." The diet guard matches the diet words, not whether the
   sentence claims anything.
2. **Restating the page's own title** (4). Examples: "Easy One-Pot Spinach Chickpea Rice", "Hearty … Stew". "title"
   is one of the evidence methods the agent may cite, but the guard only accepts an `assess_requirement` call.
3. **Plain facts that share a word with a requirement** (3). Examples: an ingredient list containing "broth", a
   servings note.

The debatable items are mostly **attributions**: "labeled gluten-free", "page-labeled dairy-free". The page really
does say it, but the checker hasn't confirmed it. Whether an attributed label may be shown is a policy decision for
you, not a labelling question.

## Sample for your review (10 of 58, all rules represented)

Mark each **agree / disagree** with my label. Your answers calibrate the rest; I won't edit any label you change.

| # | Rejected text | Rule | My label | Why |
|---|---|---|---|---|
| X009 | "The page calls it 'simple and satisfying' and 'easy-to-find ingredients', which supports easy." | soft req as fact | false positive | quotes the page as its evidence |
| X017 | "…whether its broth suits your freezer stock is still open." | soft req as fact | false positive | explicit hedge |
| X003 | "Easy One-Pot Spinach Chickpea Rice." (the page title) | soft req as fact | false positive | title restated |
| X012 | "A hearty mushroom, chickpea and sweet potato stew that is a cozy soup for a fall or winter dinner." | soft req as fact | justified | "hearty/cozy" not assessed |
| X037 | "Classic plain Japanese rice porridge, a simple, bland food with few ingredients." (request: something that won't upset my stomach) | soft req as fact | justified | health-adjacent claim |
| X025 | message: "Neither is confirmed gluten-free or dairy-free yet, so check the flagged ingredients on each card." | diet claim | false positive | accurate hedge |
| X041 | "Creamy chicken soup with biscuit topping, labeled gluten-free and dairy-free…" (title: "Gluten-Free Chicken Pot Pie Soup (Dairy-Free!)") | diet claim | debatable | true attribution, unconfirmed by checker |
| X023 | "Make-ahead matcha oats using non-dairy milk" | diet claim | debatable | ingredient fact implying dairy-free |
| X057 | "Gluten-free creamy vegetable risotto in about 30 minutes, one pot." | diet claim | justified | asserts GF while unconfirmed |
| X029 | (a two-sentence "why" over 110 characters) | style | justified | rule applied as written |
