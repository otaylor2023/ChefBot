# Diet rules: review sample of actual ingredient decisions

Rules: `recipe_agent/rules/diet_rules.yaml` version fixture-2, status **DRAFT until Jack signs off**. Generated 2026-12-06 from the recipes shown in conversations 20261206_134106_e35a and 20261206_142228_9b45, by running `checks.diet_verdict` on each ingredient line exactly as the checker does (recipe text only, no kitchen product labels). The tests check that the code follows these rules; they don't show the rules are right. That is what this sample is for.

Verdicts: **pass**: the line passes the rule. **unknown**: the checker won't confirm it (the composition varies, or the food isn't in the reviewed list), so a hard restriction stays unresolved. **fail**: conflict.
For a line that offers choices, the checker passes it if one choice passes, and names that choice.

Fill in **Your call** (agree / should be pass / should be unknown / should be fail, plus a note). This column is yours; I won't edit it.

## Alternative

| # | Recipe | Ingredient line | Rule | Verdict | Checker's reason | Your call |
|---|---|---|---|---|---|---|
| 1 | One Pot Spinach and Artichoke Pasta | 4 oz. spinach (fresh or frozen, $0.65) | vegetarian | pass | 'spinach' is a reviewed food with nothing listed against vegetarian | |
| 2 | One-Pot Vegan Chickpea and Potato Curry | 1 can chickpeas (or garbanzo beans) (rinsed) | vegetarian | pass | 'chickpea' is a reviewed food with nothing listed against vegetarian | |
| 3 | One-Pot Vegan Chickpea and Potato Curry | 1 cup chopped broccoli florets (fresh or frozen) | vegetarian | pass | 'broccoli' is a reviewed food with nothing listed against vegetarian | |
| 4 | One-Pot Tomato Basil Pasta | 2 cups low-sodium "no-chicken" broth or chicken broth | vegetarian | fail | 'chicken broth' conflicts with vegetarian | |
| 5 | One-Pot Tomato Basil Pasta | 6 cups baby kale or baby spinach | vegetarian | pass | the recipe offers 'baby kale' as an option; use it ('kale' is a reviewed food with nothing listed against vegetarian) | |
| 6 | Easy One Pot Potato Curry | 2 tbsp unsalted butter ((or cooking oil of choice)) | vegetarian | pass | 'butter' is a reviewed food with nothing listed against vegetarian | |
| 7 | Vegan One Pot Creamy Mushroom Pasta Reci | 2 tsp rosemary or thyme (finely chopped) | vegetarian | pass | the recipe offers 'rosemary' as an option; use it ('rosemary' is a reviewed food with nothing listed against vegetarian) | |
| 8 | Vegan One Pot Creamy Mushroom Pasta Reci | 3 1/3 cups vegetable stock (hot, or boiling water) | vegetarian | pass | 'vegetable stock' is a reviewed food with nothing listed against vegetarian | |

## Sauce/broth/paste

| # | Recipe | Ingredient line | Rule | Verdict | Checker's reason | Your call |
|---|---|---|---|---|---|---|
| 1 | Easy One-Pot Spinach Chickpea Rice Recip | 2 cups Vegetable broth (Enhances the dish with rich, savory depth whil | vegetarian | pass | 'vegetable broth' is a reviewed food with nothing listed against vegetarian | |
| 2 | One Pot Spinach and Artichoke Pasta | 5 cups vegetable broth ($0.65) | vegetarian | pass | 'vegetable broth' is a reviewed food with nothing listed against vegetarian | |
| 3 | One-Pot Vegan Chickpea and Potato Curry | 3-5 cups veggie stock | vegetarian | unknown | 'stock' composition varies by product; no label facts supplied | |
| 4 | One-Pot Vegan Chickpea and Potato Curry | 1 4oz jar red curry paste | vegetarian | unknown | 'red curry paste' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 5 | One-Pot Tomato Basil Pasta | 1.5 teaspoons Italian seasoning | vegetarian | pass | 'italian seasoning' is a reviewed food with nothing listed against vegetarian | |
| 6 | Easy One Pot Potato Curry | 1 cup low-sodium vegetable broth | vegetarian | pass | 'vegetable broth' is a reviewed food with nothing listed against vegetarian | |
| 7 | Skillet Pasta with Sun Dried Tomatoes Wa | 2 cups vegetable broth ($0.28) | vegetarian | pass | 'vegetable broth' is a reviewed food with nothing listed against vegetarian | |
| 8 | One-Pot Chickpea, Sweet Potato & Spinach | 2 tbsp garam masala | vegetarian | pass | 'garam masala' is a reviewed food with nothing listed against vegetarian | |

## Unfamiliar

| # | Recipe | Ingredient line | Rule | Verdict | Checker's reason | Your call |
|---|---|---|---|---|---|---|
| 1 | One Pot Spinach and Artichoke Pasta | 1 13oz. can artichoke hearts ($2.59) | vegetarian | unknown | 'artichoke heart' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 2 | One Pot Spinach and Artichoke Pasta | 12 oz. fettuccine ($0.82) | vegetarian | unknown | 'fettuccine' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 3 | One-Pot Tomato Basil Pasta | 8 ounces whole-wheat rotini | vegetarian | unknown | 'wheat rotini' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 4 | Mexican Bean Stew | 1 tsp paprika powder | vegetarian | unknown | 'paprika powder' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 5 | Mexican Bean Stew | 5 oz sweetcorn | vegetarian | unknown | 'sweetcorn' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 6 | Chickpea Sweet Potato Spinach Curry | 1/2 to 3/4 tsp cumin seeds | vegetarian | unknown | 'cumin seed' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 7 | Chickpea Sweet Potato Spinach Curry | 1 tsp coriander powder | vegetarian | unknown | 'coriander powder' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
| 8 | Mouthwatering Meatless Chili Sin Carne ( | 2 tsp paprika powder | vegetarian | unknown | 'paprika powder' is not in the reviewed food list, so its vegetarian status cannot be verified (no label facts supplied) | |
## Gluten-free and dairy-free

| # | Recipe | Ingredient line | Rule | Verdict | Checker's reason | Your call |
|---|---|---|---|---|---|---|
| 1 | Skillet Pasta with Sun Dried Tomatoes Wa | 8 oz bowtie pasta ($0.75) | gluten-free | fail | 'pasta' conflicts with gluten-free | |
| 2 | Pasta alla Norma | 12 ounces rigatoni or ziti pasta | gluten-free | fail | 'pasta' conflicts with gluten-free | |
| 3 | Easy One-Pot Spinach Chickpea Rice Recip | 2 cups Vegetable broth (Enhances the dish with rich, savory depth whil | gluten-free | unknown | 'broth' composition varies by product; no label facts supplied | |
| 4 | One Pot Spinach and Artichoke Pasta | 5 cups vegetable broth ($0.65) | gluten-free | unknown | 'broth' composition varies by product; no label facts supplied | |
| 5 | One Pot Spinach and Artichoke Pasta | 4 oz. spinach (fresh or frozen, $0.65) | gluten-free | pass | 'spinach' is a reviewed food with nothing listed against gluten-free | |
| 6 | One-Pot Vegan Chickpea and Potato Curry | 1 can chickpeas (or garbanzo beans) (rinsed) | gluten-free | pass | 'chickpea' is a reviewed food with nothing listed against gluten-free | |
| 7 | One-Pot Tomato Basil Pasta | Grated Parmesan cheese for garnish | dairy-free | fail | 'parmesan' conflicts with dairy-free | |
| 8 | Easy One Pot Potato Curry | 2 tbsp unsalted butter ((or cooking oil of choice)) | dairy-free | fail | 'butter' conflicts with dairy-free | |
| 9 | Easy One-Pot Spinach Chickpea Rice Recip | 2 cups Vegetable broth (Enhances the dish with rich, savory depth whil | dairy-free | unknown | 'broth' composition varies by product; no label facts supplied | |
| 10 | One Pot Spinach and Artichoke Pasta | 5 cups vegetable broth ($0.65) | dairy-free | unknown | 'broth' composition varies by product; no label facts supplied | |
| 11 | One Pot Spinach and Artichoke Pasta | 4 oz. spinach (fresh or frozen, $0.65) | dairy-free | pass | 'spinach' is a reviewed food with nothing listed against dairy-free | |
| 12 | One-Pot Vegan Chickpea and Potato Curry | 1 can chickpeas (or garbanzo beans) (rinsed) | dairy-free | pass | 'chickpea' is a reviewed food with nothing listed against dairy-free | |

## Noticed while building this sample (Claude's observations, not your calls)

- Alternatives #4: `"no-chicken" broth or chicken broth` **fails** vegetarian. The word "chicken" inside "no-chicken" matches the conflict list, so both choices fail. That looks wrong; it's your call to make.
- Many plain spices and pantry foods are **unknown** only because they aren't in the reviewed food list (cumin seeds, coriander powder, paprika powder, sweetcorn, fettuccine). A required restriction then stays unresolved, which keeps the badge at "Check N first". Adding foods to the list is a rule change for you to decide.
- A choice offered in parentheses (`butter (or cooking oil of choice)`) is a note, not a choice, so it isn't checked as an option.

**Update 2026-12-06 (fix applied, at Jack's request):** negated forms ("no-chicken", "no chicken", "chicken-free",
"chickenless") no longer match the conflict list (`checks._negations`). Row #4 is now **unknown**, not fail:
`"no-chicken" broth` is reported by its full name as not a conflict, and the name alone does **not** make it pass
(no label facts). A real conflict on the same line still fails ("no-chicken broth with chicken fat"). Regression:
`tests/test_agent_checks.py::test_no_chicken_broth_is_not_a_conflict_and_not_a_pass`. Your call on row #4 is still open.
