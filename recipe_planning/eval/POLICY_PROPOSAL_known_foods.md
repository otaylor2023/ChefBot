# Proposal (NOT APPLIED): dietary-policy coverage, separate from parsing/normalization fixes

Status: for Jack's decision. `rules/diet_rules.yaml` is unchanged by this proposal.

## Why this matters now
With the local catalog (547 real recipes, 6 sites), the closed-world rule ("a food not on the reviewed list is
`unknown`") leaves most recipes unconfirmed. Measured 2026-12-05 after the normalization fixes below:

| diet | lines not recognized | recipes fully recognized | recipe verdicts (pass / fail / unknown) |
|---|---|---|---|
| vegetarian | 844 / 5846 (14%) | 143 / 547 | 110 / 83 / 354 |
| vegan | 728 / 5846 | 170 / 547 | 31 / 294 / 222 |
| gluten-free | 780 / 5846 | 158 / 547 | 52 / 238 / 257 |

(Recipe verdicts here are dietary only; the user view also checks kitchen, equipment and skills.)

## Already fixed as parsing/normalization bugs (not policy; regression tests in tests/test_normalization.py)
`blueberries -> blueberrie`, `leaves -> leave`, "yellow **or** white onion" -> "yellow", "red, orange, or yellow
bell pepper" -> "red", "olive or avocado oil" -> "olive", "firm or extra-firm tofu" -> "firm", part words ("celery rib",
"broccoli floret", "pecan half", "garlic bulb"; the full name is tried first so "bay leaf" stays bay leaf), "purée",
"For spice mixture" read as an ingredient, `turkeys`/`knives` plural matching. None of these changed which foods
are compatible with which diet.

## A. Plain single foods: proposed additions to `known_foods` (each needs your yes)
Recognizing a food only means its diet status is fully decided by the existing incompatible/unknown lists.
- fruit: mango, peach, pineapple, cranberry, cherry, watermelon, fig, pear, apricot, rhubarb, pomegranate (seeds, arils), date (medjool)
- vegetables: arugula, asparagus, fennel (bulb), brussels sprout, parsnip, broccolini, serrano, olive (kalamata), caper, shiso
- spices and seeds: allspice, fennel seed, cumin seed, coriander seed, poppy seed, peppercorn, cardamom, hemp seed,
  pepita, flaxseed (meal), cream of tartar
- flours and starches: almond meal, potato starch, arrowroot starch, masa harina, farro
- other: unsweetened coconut (flakes), aquafaba, club soda, matcha, espresso powder, cocoa / cacao powder

Gluten-free note: farro is wheat (would go on the gluten_free incompatible list, not just known_foods); oats-style
cross-contamination items should stay unknown.

## B. Prepared or composite products: proposed to STAY unknown (composition varies), or get explicit per-diet rules
mayonnaise (egg: fail for vegan/egg-free), sriracha, chili garlic sauce, tomato / marinara / bbq / tonkatsu sauce,
**ponzu (often bonito: fish)**, **green curry paste (often shrimp paste)**, hummus, tahini sauce, guacamole, salsa,
basil pesto (parmesan: rennet; nuts), panko / bread crumbs, graham crackers, gluten-free flour blend, pumpkin purée,
pumpkin pie spice, za'atar, chili powder blend, doubanjiang, miso paste, sweet red bean paste, vegetable shortening,
corn syrup, agave nectar, extracts, wines and spirits (vegan fining), sourdough starter, baguette, pita, buns,
tostada shells, brand names (Earth Balance), supplements.

## C. Vague lines: correctly unknown (the recipe does not say what goes in)
"vegetables", "veggies", "mixed vegetables", "sweetener of choice", "sauce", "nuts", "pasta of your choice".

## Decision needed
1. Approve group A (all, some, or none)? 2. Keep group B unknown, or write rules for the commonest (mayonnaise,
pesto, curry paste)? I will apply exactly what you approve, re-run the dev and real-source sets to check for false
passes, and report the coverage change.
