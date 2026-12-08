# Abstract cooking mode (RoboCasa) — `chefbot_robocasa_abstract` / library `chefbot_abstract`

Branch `robocasa-abstract-mode`, built from tag `robocasa-demo-verified-2026-12-08`. The verified demo profile
(`chefbot_robocasa`, library `chefbot`) is unchanged: the files match the tag, and the demo handoff re-converts to the
same job fingerprint (`de0d063d`).

## What is abstract
| action | physical part (checked by the robot layer) | state change (environments/abstract_ops.py) | refuses |
|---|---|---|---|
| `cut(id, style)` | base at rest, target within arm reach, gripper empty, short settle | `<food>: cut (<style>, abstract)` | not_food, held, heating, cooked, already_cut |
| `add_ingredient(item, amount, unit, into)` | same, at the container | pantry decremented; `<container>: contains …`; mixed into the food when heated together (`cooked in`), stirred, or on a plate (`mixed in raw`) | missing_ingredient, insufficient_quantity, invalid_destination |

Nothing is rendered: no knife, pieces or liquid. The pantry is finite and explicit (`chefbot/libraries/chefbot_abstract/pantry.yaml`). Pantry items are ordinary recipe ingredients for the diet checks.

**Final check:** the facts `dish needs <item> <amt> <unit>[ cooked in]: met` and `dish needs <food> cut (<style>): met` are computed over the food on the plate. They hold only when the served dish has the item, so calling the tool is not enough. The oven/baking stand-in is held: it is not implemented.

## Converter rules (recipe_ir/to_robocasa.py, abstract profile only)
- A cut of a modelled food is an abstract cut, keeping its style (`wedge`, `slice`, …).
- A pantry ingredient is a measured abstract add, scaled to the one portion RoboCasa cooks (labelled `portion`).
- A garnish, sprinkle or hand-added pantry item is an abstract add, never an omission.
- "(plus more if desired)" makes only the extra optional; a truly optional item that is left out is labelled.
- Peel, rinse or trim of a kept food is a labelled `prep_assumption`. A pre-cut pantry item is too.
- An ingredient line repeated as a step, or a tip or note sentence, becomes `note`.
- Any other `other` still blocks.
- A violated hard diet or request constraint blocks the job in both profiles. This was a bridge bug: such a conflict used to be mapped away together with the kitchen gaps.

## Verified 8 Dec 2026 (Batcomputer, `$D/ChefBot_abstract`, UI :8766, viewer :8792)
- **Detailed extraction:** `sim_integration/abstract_detail.py`, conversation `20261208_143434_e761`, $0.023. Three recipes were extracted and all three are compatible: Caramelized Onions, Tomato Salad, Scrambled Eggs with Spinach and Feta.
- **Scripted, no LLM:** `scripted_cook ui_abs_* --library chefbot_abstract`. All three pass the final-state check. The late-fat negative fails on exactly the three `cooked in` requirements.
- **Agent loop through the UI:** a plain request ("something sweet and jammy made from onions to pile on burgers"), then Choose, Prepare, review, Start. Run `2026-12-08_145517_ui_abs_caramelized_onions_5108eed5_robocasa_s0`: SUCCESS, 59 tool calls (1 cut, 3 add_ingredient), $0.49.
- **Vegan negative:** onions (butter) and eggs (eggs, butter, feta) are blocked; the salad passes.

## Known limits
- One detailed extraction per recipe ran. Only 3 of the 31 text-screen candidates were extracted.
- Placing a food into a pan on the counter times out. On a burner it works from the stove side (the agent recovered).
- The salad and eggs scripts depart from the recipe's bowl, because a bowl with food spills when carried. The salad is combined on the plate; the egg is cracked and whisked in the pan.
