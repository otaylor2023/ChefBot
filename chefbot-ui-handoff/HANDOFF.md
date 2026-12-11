# ChefBot results UI redesign: implementation brief

This brief describes a redesign of the recipe results screen. The `mockups/` folder holds static HTML versions of the design. Open them in a browser and use them as the visual reference:

- `mockups/results-screen.html`: the results screen with three recipe cards and a clarification question
- `mockups/swaps-and-details.html`: the sheet that opens from "Swaps & details"
- `mockups/symbol-key.html`: every symbol and the recipe key (short-code tags), with what each means

The mockups are a visual reference, not production code. Rebuild them with the project's existing frontend stack and components. The nutrition numbers in the mockups are placeholders.

## Goal

Make the results screen quick to scan. A user should see in about three seconds what each dish is, how hard it is, what it contains nutritionally, and what they would need to buy or swap. Everything else moves behind a tap or into the trace view.

## 1. Fix first (bugs and contradictions)

1. **Raw exceptions are shown to users.** A card currently displays `AttributeError: 'NoneType' object has no attribute 'model_copy'`. Catch errors per card. Log them to the trace view and show a neutral fallback instead (for example "Couldn't load kitchen checks · Retry").
2. **Contradictory state.** The settings bar says "Not assessed: ingredients on hand" while cards show "Missing ingredients." When ingredients aren't assessed, the cards must not claim anything is missing. Show "Kitchen not checked" instead.
3. **Engineering labels on the user surface.** Remove these from the main UI and keep them in the trace view: "confirmed on all", "judged on 3 of 3 recipes", "cozy · likely", the "13.3s · web searches 0, pages fetched 0" line, and the Decision log expander. Keep one small "How these were picked" link that opens the trace.

## 2. Recipe card anatomy (top to bottom)

| Element | Content | Data needed |
|---|---|---|
| Photo | Real dish photo, about 200px tall, `object-fit: cover` | photo URL (don't drop it at any stage of the pipeline) |
| Status badge (photo, top left) | One of: **Ready to cook** · **Ready with N swaps** · **Buy N** · **Not possible here** | readiness summary (see §3) |
| Title + source | Title (18px, semibold), then the source domain as a link | title, source URL |
| Recipe tags | Row of short-code tags (V, GF, HP, Q, OP…), see §5a | tag results with state |
| Stat row | Clock + total time · People + servings · Difficulty bars + Easy/Medium/Involved · optional coaching note ("Coached sauce step") | total time, servings, difficulty (§4) |
| Nutrition strip | kcal · protein · carbs · fiber per serving, then one line: "Per serving · from the recipe / estimated · contains dairy, gluten" | nutrition + provenance (§5), allergens |
| Kitchen bar | Segmented bar: green = have, blue = swap, orange = buy, then the text "7 in your kitchen · 1 swap · 2 to buy" | counts from §3 |
| Why line | One sentence, max ~110 characters, on why it fits or the main tradeoff | agent output (enforce the length) |
| Actions | **Choose** (primary) and **Swaps & details** (secondary) | — |

Rules:

- No more than one sentence of free text per card.
- Every icon has a text label next to it. Never rely on color alone.
- Hide preference labels that every result satisfies ("dish: pasta" on all cards). Show a label on a card only when it differs between cards.

## 3. Readiness logic (have / swap / buy)

Classify each ingredient and piece of equipment in the recipe:

- **have**: present in the kitchen snapshot in sufficient quantity
- **swap**: missing, but a known substitution is available (ingredient or tool), e.g. pecorino → parmesan, fire-roasted tomatoes → canned tomatoes + smoked paprika, blender → potato masher
- **buy**: missing with no acceptable swap
- **low**: present but possibly insufficient. Count it under "have" and flag it in the details sheet ("Recipe needs 1 tbsp cumin. Your kitchen shows about 1 tsp.")
- Assumed staples (salt, water, and black pepper if the product decides so) don't count.

Badge mapping:

- buy = 0 and swap = 0 → **Ready to cook** (green check)
- buy = 0 and swap > 0 → **Ready with N swaps** (blue swap arrows)
- buy > 0 → **Buy N** (orange cart)
- blocked by a hard constraint (missing appliance with no swap, operation the selected cook or robot can't perform) → **Not possible here** (grey)

Swaps must never apply silently to a hard dietary restriction. A swap that could affect a restriction (stock of unknown type, a cheese that may contain animal rennet) becomes a question for the user, not an automatic swap.

## 4. Difficulty

Derive it from recipe facts, not free text: active time, step count, number of distinct techniques, and whether any step is error-prone (emulsions, tempering, deep frying).

- **Easy** (1 bar, green-dark): few steps, basic techniques
- **Medium** (2 bars, orange): includes one tricky step. Show "Coached sauce step" or similar in the stat row
- **Involved** (3 bars, dark red): long or technique-heavy

## 5. Nutrition and provenance

1. Read `nutrition` from the recipe page's schema.org Recipe JSON-LD when it's there. Check whether the current ingestion keeps this field, because many recipe sites publish it.
2. Otherwise, estimate from normalized ingredients and quantities with a nutrition database (e.g. USDA FoodData Central).
3. Store the provenance with each value: `source` | `estimated`. Show a filled dot for source values and an outlined dot for estimates.
4. Recalculate per serving when the user changes the portion in the details sheet.
5. Nutrition tags (HP, HF, LC, LS) come from thresholds on per-serving values (§5a). Make no health claims.

## 5a. Recipe tags (the recipe key)

Short-code tags appear under the title on every card and in the details sheet header. `mockups/symbol-key.html` shows the full key. Render each tag as an `<abbr>` with the full name in `title` and an accessible label. Tapping a tag adds it as a need in the conversation.

| Family | Tags | Color (background / text) |
|---|---|---|
| Diet | V Vegetarian · VG Vegan · GF Gluten-free · DF Dairy-free · NF Nut-free | `#E3EFE6` / `#24543A` |
| Nutrition | HP High protein · HF High fiber · LC Low carb · LS Lower sodium | `#E3ECF7` / `#1F4C85` |
| Cooking method | OP One pot · AF Air fryer · PC Pressure cooker · SC Slow cooker · NC No cooking | `#F1ECE4` / `#5B4A33` |
| Planning | Q Under 30 minutes · MP Good for meal prep · FM Freezer friendly · KF Kid friendly | `#ECE7F3` / `#4E3B7A` |

Tags are **computed per recipe from its facts**, never copied from a source site's categories as truth. A source's own category can count as evidence.

Each tag has a state, and the state changes how it looks:

| State | Look | When |
|---|---|---|
| Confirmed | Solid family color, e.g. `V` | The check passes with evidence for every ingredient |
| Not confirmed | White background, dashed border, question mark, e.g. `GF?` | At least one ingredient can't be verified (broth, soy sauce, oats, pecorino rennet) |
| You asked for this | Filled dark (`#2F6B45` background, white text) | The tag matches a need in the current conversation |
| Not in your kitchen | Grey, struck through, e.g. `AF` | A method tag needs an appliance missing from the kitchen snapshot |

A failed diet check never shows the tag at all.

How each tag is derived:

- **Diet tags (V, VG, GF, DF, NF)**: from the existing restriction checker at ingredient level. Use the same evidence rules as hard restrictions. A `?` tag must never count as satisfying a hard restriction the user stated. It becomes a question to the user instead.
- **Nutrition tags (HP, HF, LC, LS)**: thresholds on per-serving values, kept in one config file so the product can tune them (for example HP ≥ 25 g protein, HF ≥ 8 g fiber, LC ≤ 20 g net carbs, LS ≤ 600 mg sodium; these are starting points to review, not settled values). If the nutrition is estimated, the tag's tooltip says so.
- **Method tags (OP, AF, PC, SC, NC)**: from Recipe IR or equipment cues. OP means all cooking happens in one vessel.
- **Q**: total time ≤ 30 minutes **including** passive time such as marinating, resting and chilling.
- **MP, FM, KF**: judgment tags. Use the source page's own statements where they exist ("freezes well," "keeps 4 days"), otherwise the agent's inference. The tooltip marks inferred ones as "suggested."

Display rules: show up to 5 tags on a card, with a "+N" overflow. Order them: tags the user asked for first, then diet, nutrition, method, planning.

## 6. Swaps & details sheet

Opens from the card (a modal sheet on desktop, a bottom sheet on mobile). Sections:

- **Header**: photo thumbnail, title, source, "10 min hands-on · 25 min total · 6 steps · techniques"
- **Per serving** (left column): large kcal number, protein/carbs/fat bar with percentages, rows for protein, carbs, fat, fiber and sodium with provenance dots, and a portion stepper ("1 of 4")
- **Diet checks**: a ✓ or ⚠ line for each restriction, with a short reason
- **To buy**: item, quantity, price if known, and an **Add to list** button
- **Swaps**: "original (struck through) → replacement," a one-line effect note, and a toggle (**Using** / **Use swap**). Toggling recalculates the card's badge and kitchen bar
- **In your kitchen**: ingredient chips, with any "may be low" chip highlighted
- **Footer**: Back to options · **Choose this recipe**

## 7. Conversation elements

- Constraint chips above the results with icons ("Pasta or soup", "Cozy", "Vegetarian") and a "+ Add a need" chip.
- Clarifying questions render as button groups, not text. Example: "Quick check on the freezer stock:" **Vegetable** · **Chicken** · **Not sure**, plus one line saying what "Not sure" will do.
- Below the cards: **Show 3 different** (shuffle icon) and **Compare side by side**.

## 8. Design tokens

| Token | Value |
|---|---|
| Background | `#F6F4EE` |
| Surface (cards) | `#FFFFFF`, radius 16px, shadow `0 1px 2px rgba(0,0,0,.06), 0 4px 16px rgba(0,0,0,.05)` |
| Text / muted | `#1F2420` / `#5E655F` |
| Primary (buttons) | `#2F4F3E` |
| Have (green) | bar `#3B7A57`, icon `#2F6B45` |
| Swap (blue) | bar `#7FA7D9`, text/icon `#2B5C9E` |
| Buy (orange) | bar `#D9822B`, text/icon `#9A4510` |
| Font | Inter, weights 400/500/600/700 |
| Touch targets | at least 44px |

Icons: the mockups use simple inline stroke icons. In production, a set such as Lucide fits: `Clock`, `Users`, `CookingPot`, `Leaf`, `ShoppingCart`, `ArrowLeftRight`, `Ban`, `Check`, `CircleAlert`, `CircleHelp`, `Shuffle`, `Columns2`.

## 9. Acceptance checklist

- [ ] No stack traces or exception text anywhere in the user UI
- [ ] Cards never say "missing" when ingredients on hand aren't assessed
- [ ] Every card shows a photo or a neutral placeholder, never a broken image
- [ ] Status badge, stat row, nutrition strip and kitchen bar render for every card, with graceful "—" when data is absent
- [ ] Every nutrition number carries provenance
- [ ] Recipe tags are computed from recipe facts, show their state (confirmed / `?` / asked for / not in your kitchen), and a `?` diet tag never satisfies a hard restriction
- [ ] Toggling a swap updates the badge and the kitchen bar
- [ ] Clarifying questions are buttons, and "Not sure" on a hard restriction keeps the restriction safe
- [ ] Layout works at 390px wide: cards stack, and the details sheet becomes one column
- [ ] Engineering details reachable only via "How these were picked" (trace view)

## 10. Visual principles (settled 2026-12-06; implemented in `recipe_agent/static/chat.html`, `<style id="v2">`)

1. **Food first, checks right beside it.** The photo leads each card and its status pill sits on the photo. When there is no photo, use the striped placeholder with an icon and one plain line ("No photo on the recipe page" / "Photo didn't load"). Never leave a blank box.
2. **One display voice, used sparingly.** Bricolage Grotesque is for the wordmark, dish and sheet titles, the empty-state line, clarification questions and nutrition numbers (tabular). Everything else is Inter. Section labels are small caps in `--ink2`, not grey.
3. **One status language.** Colour plus shape carries the state: solid = confirmed, dashed = not confirmed, striped = unknown amount. Each fact is said once: the pill gives the state and the line below gives the reason. Links are underlined, not dotted.
4. **Plain words on the user surface.** Say "what you have", "your equipment", "who's cooking", and "your setup as saved then (version N)". Ids, rule versions and "computed now" details go in tooltips and the trace views. Engineering links live in "See how this worked" (/flow), not the main header.
5. **Honest history.** Older cards say what they were checked against and that things have changed since, and Details offers a recheck. Never hide that a result is older or unconfirmed.
6. **Bounded, balanced layouts.** Card widths: one card at most 460px, two cards at most 420px each, three or more in a fluid grid of cards at least 300px wide. Photos are 16:10. Cards stack below 700px. On phones the three setup controls are compact rows, visible without horizontal scrolling.
7. **Shared tokens.**
   - Radii: card and section 16, control 10, pill 999.
   - Spacing: 4 / 8 / 12 / 16 / 24 / 32.
   - Colour: the handoff palette plus `--paper #FBFAF6` for inset panels.
   - Rounding: kcal and mg whole numbers; grams to 0.1 below 10 g. This is display only.
8. **Accessible by default.**
   - A green 2px `:focus-visible` ring, offset so it shows on green controls too.
   - Text contrast at least 4.5:1 (muted text 5.45:1 on the background).
   - Touch targets at least 40–44px.
   - Reduced motion respected.
   - /flow uses the same display face and focus ring with denser spacing.
9. **Restraint.** No decorative elements. Add a new visual treatment only when it encodes a real state.
