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
- **Agent loop, salad and eggs (UI, natural requests).** Both failed on the first attempt and passed after a fix:
  - Salad: run `153805` failed because the agent cut "quarter"; the cut tool did not offer "wedge" (fixed in 47f0d68). Run `2026-12-08_162027_ui_abs_tomato_salad_67831924_robocasa_s0` passed: 45 calls, $0.38, 8/8 abstract requirements met.
  - Eggs: run `154246` hit 250 turns because the agent repeated pantry adds; abstract facts were not in its prompt. 0c3bd71 fixed this: TaskState lists the abstract actions already done, and job limits can no longer raise the caller's cost cap. Run `2026-12-08_162439_ui_abs_scrambled_eggs_with_spinach_and_feta_b9bbce4c_robocasa_s0` passed: 73 calls, $0.59, each pantry item added once.
- **Discoverability (31608ca).** RoboCasa searches quick-check a 150-hit BM25 window and keep up to 4 runnable matches; Tomato Salad ranked 55–105 for the agent's own queries. All three were then found on the first turn:
  - "a fresh no-cook tomato side for a hot evening" → Tomato Salad;
  - "a quick breakfast with eggs and some greens" or "I have eggs and spinach, what can I make for breakfast?" → the eggs;
  - "something sweet and jammy made from onions to pile on burgers" → the onions.
  Refinements: "something lighter" moves to other egg dishes, and "make it vegan" on the onions asks before swapping. No phrase is mapped to a recipe.

## Shrimp Pasta al Pomodoro (team-supplied demo recipe, 8 Dec 2026)
The recipe comes from the ChefBot Demo Plan (Olivia, 7 Dec): `catalog_supplied/shrimp_pasta_al_pomodoro.json`, url
`supplied://chefbot-team/shrimp-pasta-al-pomodoro`. It is found from the supplied catalog, with no web search. The card image is from a
**similar** dish online (myglobalcuisine.com, "Pasta al Pomodoro with Shrimp", long pasta), labelled as such. It is not this recipe.

**Added to abstract mode (only what this dish needed):**
| piece | what it is | where |
|---|---|---|
| liquid contents | the pot starts with its water (pre-salted, per the recipe); water is not an amount, it heats and boils | `start`, `liquids.water` in pantry.yaml |
| simulated cook stages | each item in a heated container accumulates seconds of heat: pasta cooks only while the water boils and it is not lifted out | `cook` tables; `abstract_ops.update` |
| `drain(id, into?)` | ABSTRACT sieve: `into` tips everything but the water into another container (drained); no `into` lifts it out and holds it (stops cooking, as the recipe says) | `chefbot/skills/drain` |
| serve in the pan | the dish is checked in the pan it was cooked in; no plate, no bowl, no scooping | `serve_in` |
| two burners | the planner prompt and the script handle two lit burners, one arm acting at a time | prompt, `scripted_cook` |
| two-track view | the run viewer's Story page draws each container's burner, adds, stages, the drain and the join, plus the one arm's actions | `run_story.cook_tracks`, `run_live.html` |

**Final check:** all 9 measured adds in the pan; pasta cooked and drained; garlic fragrant; tomatoes simmered; shrimp cooked;
everything stirred 60 s after the drain. Forbidden: any burner on, burnt, overcooked, fridge open.

**Simulated time, not a time scale.** The clock is simulated kitchen seconds. Waits skip simulated time, so a 20-minute
cook runs in about 4 minutes of wall time (the correct script: 1202 s simulated, 224 s wall). The cook model runs at
1:1 simulated seconds. Stages are simulation bookkeeping, not food-safety measurements (the recipe's 63 °C for shrimp
is not modelled).

**Thresholds** (seconds of heat): water boils at 300. Pasta is cooked at 540 and overcooked at 780; the overcooked
value is our assumption. Garlic is fragrant at 60. Tomatoes simmer at 30 and are simmered at 420. Shrimp is cooked at
180 and overcooked at 300 ("no more than 5 min").

**Physical-robot plan vs simulation (kept separate):**
- The plan starts with the pot on burner 1 and the pan on burner 2. RoboCasa spawns objects on counters only, so the robot first carries
  the saucepan and the pan onto two burners far apart. A pan placed next to the saucepan knocked it off its burner once.
- The saucepan stands in for the pasta pot and `pan` for the sauce pan. The sieve is `drain()`: no sieve or water is rendered.
- The pre-minced garlic, peeled/thawed shrimp, opened can, grated parmesan and measured cups are labelled prep assumptions.

**Verified (Batcomputer, scripted, no LLM; `--library chefbot_abstract`):**
- `ui_abs_shrimp_pasta_al_pomodoro`: SUCCESS, 123 calls (11 recovered), 1202 s simulated. Both burners were lit together for 9:06; the pasta was lifted and held at 15:00 and joined at 18:11.
- Each negative fails on exactly its own rule:
  - `_raw_shrimp`: only `shrimp cooked` is missing.
  - `_no_drain`: the pasta is not in the pan, not drained, not combined.
  - `_burner_left_on`: nothing is missing; `burner_*: on` is forbidden and present.
- The UI's detailed extraction split the steps into fragments, which lost the serve cue and the 60 s stir. For a supplied recipe the bridge now
  passes its own sentences (`source_steps`), and they appear verbatim in the agent's prompt. The three earlier recipes convert identically.

**Agent loop through the UI** ("Shrimp pasta al pomodoro" → Choose → Prepare → review 26 changes → Start, $2 cap, job
`ui_abs_shrimp_pasta_al_pomodoro_a249af8e`). Neither run has passed yet:
- Run `2026-12-08_174458_…`: FAILED at the $2.00 cap (152 calls). Two bugs on our side caused it:
  - `check_doneness` said "no food" for abstract contents, so the agent timed things by hand. It drained the pasta at 8:57 of heat (cooked is 9:00) and added the shrimp before the tomatoes had simmered.
  - Its pan on the neighbouring burner pushed the saucepan off. The empty-burner safety then switched that burner off three times.
  - Fixed in 9492249: `check_doneness` reports ABSTRACT stages and heat, the empty-burner event names where the pot went, and the prompt says to use non-neighbouring burners.
- Run `2026-12-08_180617_…`: FAILED on one requirement, $1.95, 159 calls, 1149 s simulated.
  - The order was right: water first; pasta at the boil (6:51); the sauce while the pasta cooked, with both burners lit together for 11:29; shrimp after "tomatoes simmered" (15:18); the drain-join at 18:20; both burners off; basil and parmesan.
  - 12 of 13 requirements met, nothing forbidden.
  - Missing: the 60 s stir after the join. After the drain the wooden spoon could not be picked up (`grasp_failed`, then `unreachable` five times). The agent's summary said so. The check does not count a stir that did not happen.
- Run `2026-12-08_185705_…` (started from the UI, not by this session): FAILED on one requirement, $1.39, 130 calls.
  - 12 of 13 requirements met, nothing forbidden.
  - The agent stirred 2 × 30 s, but the counter credited 54 s: single 0.5 s samples read the spoon as still mid-stir.
  - Fixed in c5ac560: an interval counts when the sample at either end of it shows the stir. The overcount is at most 0.5 s. Not yet re-run.

## Known limits
- In the eggs run the pan was set down over the plate after serving, so the world state reads "plate: inside pan". The final check does not test it.
- In abstract mode, cards still show "Problem: Needs knife / cutting board" even though the converter treats cutting as abstract.
- Vegan with red wine vinegar is "not confirmed" (the conservative wine rule, pending Jack).
- Gremolata is a pantry item, supplied ready-made; the robot does not make the sub-recipe.
- One detailed extraction per recipe ran. Only 3 of the 31 text-screen candidates were extracted.
- Placing a food into a pan on the counter times out. On a burner it works from the stove side (the agent recovered).
- The salad and eggs scripts depart from the recipe's bowl, because a bowl with food spills when carried. The salad is combined on the plate; the egg is cracked and whisked in the pan.
