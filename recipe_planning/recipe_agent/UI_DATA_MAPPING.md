# Results UI redesign: mockup → backend data (inspected 2026-12-06 14:20, before any UI change)

Sources inspected: `/api/agent/session/<sid>` (turn `result.json`: `cards[]`, `looking_for`, `shared_concerns`, `question`,
`context`), `/api/agent/recipe/<sid>/<cid>` (details), `/api/agent/select` (selection result), the checker's
`Recommendation.results` (not sent to the UI today), and the stored recipe JSON-LD. Journey: `20261206_134106_e35a`.
Handoff: `mac_chefbot-recipe/chefbot-ui-handoff/HANDOFF.md`; mockups in its `mockups/` folder. It is not under
`docs/design/`.

## A. Contradictions and missing data (found first)

| # | Where | Problem | Kind |
|---|---|---|---|
| A1 | Details panel, select box | `catch(e)` prints `e.message` to the user (the `AttributeError ... model_copy` from a reloaded session was shown this way; that backend bug is fixed, but any error still shows raw). | frontend bug |
| A2 | Restored older turns | The switch bar shows the CURRENT switches, while older cards were checked under different ones (turn 1 checked ingredients; turn 2 turned them off). The page then reads "Not assessed: ingredients on hand" above cards saying "Missing 8 ingredients". Each card carries `context`, but the UI ignores it. | frontend: card-context ignored |
| A3 | Badge | The badge is `fit == "full"` → "Fits your request"/"Fits what was checked". With switches off, `label = eligible` only means "nothing that was checked failed", so mapping it to "Ready to cook" would be a false claim. Readiness has four independent parts that the card collapses: request fit, kitchen, equipment, cook/robot. Detailed-plan status is a fifth, separate part. | needs a readiness object |
| A4 | Kitchen bar | The card has only blocker counts (`kitchen.counts.missing`, `.quantities`). The checker produces a verdict for EVERY ingredient (pass = have, incl. staples; fail = buy; unknown = amount unknown), but passes are not sent. So "7 in your kitchen" cannot be drawn today. | exists, needs exposing |
| A5 | "Swap" segment / "Ready with N swaps" | There is no substitution knowledge base. Two kinds of "swap" exist: (a) alternatives the RECIPE itself names (`(or use curry powder)`); the checker already passes them, evidence "the recipe allows 'X'"; (b) the agent's `substitutions[{for,use}]`, marked "proposed by the agent; not checked", with no amount. Neither is a checked variant. "Ready with N swaps" can only count swaps that were actually rechecked. | (a) exposing; (b) new: variant check |
| A6 | Swap effect note, replacement amounts | The mockup's "Add ½ tsp smoked paprika" and "Soup comes out a little chunkier" have no source in our data. Agent swaps carry no amount. | unavailable: shown as "amount not given" |
| A7 | Nutrition strip | Cards carry no nutrition. Details reads the page's JSON-LD `nutrition` (strings such as `"367 kcal"`, `"15 g"`, plus `servingSize`). Of 15 journey recipes: 3 publish none; 1 publishes values with no `servingSize`; 1 uses "1 cup"; the rest "1 serving". There is no estimation code and no nutrition database. | exists (source only); estimation = new backend + data source, not built |
| A8 | "contains dairy, gluten" allergen line | The checker only evaluates the restrictions in the request (it says nothing about dairy unless dairy-free was asked). Listing allergens would be a new claim. | unavailable |
| A9 | Diet leaf badge | `constraint_status[cid] == "pass"` exists per restriction. In this journey vegetarian is `unknown` on every later card (labels not supplied), so no leaf may show. | exists |
| A10 | Difficulty bars + "Coached sauce step" | There is no difficulty field and no technique/error-prone-step detection. Facts that exist: step count (source steps, or IR steps after selection), total time, servings. `prepTime`/`cookTime` sit in JSON-LD for some pages. | rating = new backend behavior (not built); show the factual step count |
| A11 | Highlights (One pot, High fiber) | There are no flags. "High fiber" would need agreed thresholds on per-serving source values (a product decision). "One pot" would need evidence from the steps. | unavailable |
| A12 | To buy: price, Add to list | There is no price data and no shopping list. | unavailable |
| A13 | Portion stepper | Values are per the page's stated serving; "1 of 4" recalculation is simple arithmetic but would present derived numbers. | not built (values stay "per serving, as published") |
| A14 | "Low" chip ("Recipe needs 1 tbsp cumin. Your kitchen shows about 1 tsp.") | The checker emits `inventory unknown` with this kind of text ("needs 0.5 inch but the kitchen lists 50 g; no conversion"), and `fail` when there is clearly too little. "Low" = an unknown amount, shown with the checker's sentence. | exists, needs exposing |
| A15 | Engineering labels on the user surface | `looking_for[].how` ("confirmed on 0 of 2", "judged on 1 of 2"), the "· likely" tags, the timing/searches line and the decision-log expander all sit on the main UI. | move to the trace view |
| A16 | Why line | The enforced limit is 220 characters; the brief wants about 110. | backend validator change |
| A17 | Concern names | `_ing_name` turned "1.5 to 2 cups chopped or baby spinach" into "cups" (unit stripped after prep words). | bug |
| A18 | Readiness vs plan | A card can look fine while the validated plan is "blocked" (journey: 7 unverified labels). Plan status (not prepared / exploratory / validated: ready / validated: blocked) must be its own line, never merged into the kitchen badge. | exists (selection result) |

## B. Mapping

| Mockup element | Current field / source | Meaning | Missing / contradiction |
|---|---|---|---|
| Photo | `card.image` (page `og:image`/JSON-LD) | real page photo | Fallback placeholder exists; keep it |
| Status badge | `card.label`, `dimensions`, `kitchen.counts`, `context` | checker label + blocker counts | A3, A4, A5: needs `readiness` |
| Diet badge | `card.constraint_status` | per-restriction worst verdict | Leaf only on `pass` (A9) |
| Title + source | `title`, `url`, `site` | page facts | none |
| Stat row: time, servings | `total_time_min`, `servings` | page facts | can be null → "—" |
| Stat row: difficulty | — | — | A10: show "N steps" instead (fact) |
| Stat row: highlight | — | — | A11 |
| Nutrition strip | details endpoint only (`nutrition.values`, `serving_basis`, `source`) | page-published, not computed | A7: add to the card; missing stays "—"; never labelled "estimated" |
| Kitchen bar | `kitchen.counts` (blockers only) | buy / unknown counts | A4: needs have/staple/recipe-alternative counts; "not checked" when inventory is off |
| Why line | `card.why` | agent sentence, validated | A16 |
| Choose / Swaps & details | Choose = client mark → Prepare plan (`/api/agent/select`); Details panel | | rebuild as a sheet |
| Constraint chips | `looking_for` | request items + check counts | A15: chips only; counts go to the trace |
| Clarifying buttons | `question{text, options, extra, kind}` | already buttons | add one line on what "Not sure" does (it keeps the check unresolved) |
| Sheet: header | `title`, `site`, `total_time_min`, steps | | "hands-on time" only when the page has `prepTime` (not exposed yet) |
| Sheet: per serving | nutrition values + `servingSize` | page-published | macro % bar is arithmetic on page values; fat/sodium shown when published |
| Sheet: diet checks | `/recipe` `restriction_checks` (verdict + text) | checker results | ⚠ for unknown, ✓ for pass; a fail would be excluded upstream |
| Sheet: to buy | checker `inventory fail` (`missing` = recipe line) | missing from the snapshot | quantity = the recipe line as written; no price (A12) |
| Sheet: swaps | `card.substitutions` (agent) + recipe-named alternatives | proposals / source options | A5, A6: show "suggested, not checked" or "checked variant" with per-dimension reassessment |
| Sheet: in your kitchen | checker `inventory pass/unknown` | have / amount unknown | A4, A14 |
| Concerns (kept) | `card.concerns[{group, text, detail, check_event}]` | problem / check / tradeoff, linked to the check event | preserve; "Missing …" must not appear when inventory is not assessed (true today: those results are dropped) |

## C. Split

**Exists, needs exposing (built in this pass):**
- per-ingredient inventory verdicts (have / staple / recipe alternative / buy / amount unknown);
- the page's published nutrition, on the card;
- step count;
- per-restriction status (diet badge);
- plan status;
- card context (A2);
- the shorter why limit (A16);
- the name cleanup fix (A17).

**New backend behavior:**
- Built: a **swap check** endpoint. It rebuilds the recipe with the replacement ingredient and reruns the binding checker under the card's switches. It reports, per dimension, what was reassessed: restrictions ✓, kitchen presence ✓, quantity ✗ (no amount given), nutrition ✗ (not recalculated). It writes a trace event. A swap whose restriction result is not `pass` cannot be used; it becomes a question.
- Not built (stay visibly unavailable):
  - nutrition estimation (needs a database);
  - allergen listing;
  - difficulty rating;
  - highlights;
  - prices and a shopping list;
  - portion recalculation;
  - a curated substitution list;
  - "Compare side by side".

## D. Recipe tags (HANDOFF §5a, added 2026-12-06): tag → evidence → check, before implementation

**Four separate dimensions per tag, which can coexist:**
1. **Recipe fact**: does the evidence say the recipe has the property?
2. **Verification status**:
   - `confirmed`: a reviewed rule passed on every relevant item;
   - `unconfirmed`: the evidence is missing, ambiguous, or one item can't be verified;
   - `page says`: the source page states it, and ChefBot has not checked it.
3. **Requested in this conversation**: none, prefer (a soft request item) or require (a hard request item). It is
   read from the parsed request, never from the tag itself.
4. **Kitchen availability** (method tags only): available, missing, or not checked (the equipment switch is off).

| Tag | Evidence that exists | Check | Confirmed when | Unconfirmed / hidden |
|---|---|---|---|---|
| V VG GF DF NF | ingredient lines; `diet_rules.yaml` fixture-2 (still a DRAFT pending your sign-off) | **requested diet**: the binding checker's own result for that restriction (`constraint_status`, kitchen product labels included). **Not requested**: the same `checks.diet_verdict` over the recipe's ingredient text only | every line passes | requested and not passing: shown as `GF?`, and it never satisfies the restriction (the card's badge and question already handle that). Not requested and not passing: **not shown** (no `?` clutter, and a failure never shows a tag). |
| DF NF | same | same | same, and the tooltip says "ingredient check only, not an allergen or cross-contact statement" | an absent DF/NF tag is **not** a "contains" claim. No allergen list is derived from these checks. |
| HP HF LC LS | page JSON-LD nutrition (747 of 1007 stored recipes publish a `servingSize`) | thresholds in `rules/tag_definitions.yaml` (product definitions, not health standards): HP protein ≥ 25 g, HF fiber ≥ 8 g, LC net carbs (carbs − fiber) ≤ 20 g, LS sodium ≤ 600 mg, all per the page's serving | the value is published with an expected unit **and** the page states a serving size | missing serving size, a missing or unparseable value, or an unexpected unit → unconfirmed: shown only if requested, otherwise hidden. Inspecting the tag shows the definition, the value, the serving basis and the source. No estimates (no nutrition database). |
| Q (≤ 30 min elapsed) | JSON-LD `totalTime` (850/1007), or `prepTime + cookTime`, or a "total time:" text line; waits written in the steps ("marinate 2 hours", "overnight", "chill 30 minutes") | elapsed time = the published `totalTime`, which already includes any wait the publisher counted. A wait in the steps is added **only** when it clearly isn't included (stated wait > total, or the total comes from prep + cook, which excludes waits) | the time source is known, elapsed ≤ 30, and no stated wait is left unaccounted for | no time published, or a stated wait that may or may not be in the total → unconfirmed. The source and the arithmetic are shown on inspection. |
| OP (one pot) | `cand.equipment` (equipment cues from the steps); Recipe IR steps when the detailed check ran | exactly one cooking vessel among the cues (skillet / saucepan / pan / baking dish / baking sheet / slow cooker …) | one vessel, from IR steps or from step cues | the cues are a text heuristic, so OP from cues is labeled "from equipment words in the steps" |
| AF PC SC | equipment cues (the checker's `equipment.yaml` has slow cooker but **no** air fryer or pressure cooker) | tag-only cue words in `tag_definitions.yaml` (the checker's rules stay unchanged). Kitchen availability compares against the kitchen snapshot's equipment | the appliance is named in the steps | kitchen missing → struck through `AF`; equipment switch off → "not checked" |
| NC (no cooking) | equipment cues + IR operations | no heat source (stovetop, oven, microwave, grill, appliance) in the cues | none named, **and** the steps are from IR | cue-only → unconfirmed (heat can be implied without being named) → hidden unless requested |
| MP FM | page text: "freezes well", "freeze for up to 3 months", "make ahead", "keeps 4 days", "meal prep" | statement match in the description, notes or steps; the quote is kept as evidence | never "confirmed": shown as **page says**, with the quote | no statement → not shown. There is no agent inference yet (not built), so nothing appears as "suggested". |
| KF | rarely stated (91/1007 mention "kid" at all) | statement only ("kid-friendly", "kids love") | page says only | **not shown by default**; it appears only if you ask for it. |

**Display:**
- At most 5 tags on a card: requested tags first, then diet, nutrition, method, planning. A "+N" opens the sheet, which
  lists every tag with its evidence.
- Each tag is a button with an `<abbr>` code and an aria-label naming the full tag and its state. A "Tag key" link
  opens the symbol key.
- Tapping a tag gives a choice: **Prefer this** or **Require this**. Either one sends a visible message to the
  conversation, so the parsed request (and the need chips) decide what changed. Nothing silently becomes a hard
  restriction. A diet that is already required shows "Required in this chat" and offers no downgrade.

**Recorded vs current:** cards recorded before tags existed get their tags from the details endpoint, computed now
from the stored recipe with the current rules. The UI says so.
