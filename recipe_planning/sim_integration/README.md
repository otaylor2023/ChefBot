# Recipe agent → ChefBot symbolic simulator

Status 2026-12-06. Two corpus recipes run in the simulator as explicitly **adapted variants** and reach their expected
final state. Every published recipe tried is blocked, and so are the four negative cases. All blocked cases are
refused **before** a scene is built.

"Simulator" here means ChefBot's **symbolic** environment (`chefbot/environments/symbolic`), driven through ChefBot's
own agent loop (`plan_loop` AgentSession / AgentRunner) by a **scripted policy, not an LLM**. Each step's `complete`
is judged by ground truth (TruthChecker on the world's relation lines). The run is judged by the job's
`symbolic.success` rules, not by "no exception". RoboCasa was not run (it is not installed here).
Simulator code: ChefBot `origin/main` **c5fac1a**, read-only, unmodified.

## Results

| Recipe (corpus URL) | Recipe checks (published) | Binding | Ran in sim | Expected final state |
|---|---|---|---|---|
| R1 How to Make Scrambled Eggs, loveandlemons.com/scrambled-eggs-recipe/ | blocked | published: blocked; **adapted: executable** | adapted: yes (173 tool calls, 0 failed, 1488 s sim time) | **reached** |
| R2 Za'atar Olive Oil Fried Eggs, themediterraneandish.com/zaatar-olive-oil-fried-eggs/ | blocked | published: blocked; **adapted: executable** | adapted: yes (69 calls, 0 failed, 634 s) | **reached** |
| R3 How to Make Perfect Soft Boiled Eggs, budgetbytes.com/make-soft-boiled-eggs/ | blocked | blocked | refused | n/a |
| R4 Chinese Steamed Eggs, budgetbytes.com/chinese-steamed-eggs/ | blocked | blocked | refused | n/a |
| R5 Easy Caramelized Onions (Oil-Free!), minimalistbaker.com/easy-caramelized-onions-oil-free/ | blocked | blocked | refused | n/a |
| N1 R1-adapted, no milk in the scene | n/a | blocked: missing_ingredient | refused | n/a |
| N2 R1-adapted, 2 eggs for 3 | n/a | blocked: insufficient_quantity | refused | n/a |
| N3 R1-adapted, no egg cracker | n/a | blocked: missing_equipment | refused | n/a |
| N4 R1-adapted with "season to taste" kept | n/a | blocked: unsupported_operation (season) | refused | n/a |

- **Recipe checks** are the recipe agent's own: Recipe IR extraction (Haiku, $0.027 for all five) plus the kitchen,
  equipment and capability checks and the handoff against `chefbot_sim`. All five published recipes were blocked.
- **Adapted variants** remove only what `adaptations.yaml` names, each with a reason. The job says `ADAPTED` in its goal and in
  every step's hint, and the published verdict stays blocked:
  - R1: no oil or butter for the pan, no salt or pepper, and the "brush pan" and "season" steps are dropped.
  - R2: dry pan; no oil, salt or za'atar; the "heat to medium", "tilt for shimmer" and "season" steps are dropped; "turn off the burner" is
    **added** because the published recipe never turns the heat off.
- **Final states reached** (ground truth, `runs/sim_integration/<recipe>_adapted/final_state.txt`):
  - R1: 3 cracked eggs in the pan, beaten, scrambled, cook state `set` (213 s of heat), and the milk is in the pan.
    No shell, no splatter, the fridge is closed and every burner is off.
  - R2: 1 cracked egg in the pan, `set`, "set in one piece, not scrambled" (191 s of heat), and every burner is off.

Only two recipes passed. The 3 to 5 you asked for aren't in this corpus under today's simulator (see the coverage
count below). Passing the initial filter is not enough: R3, R4 and R5 pass it and still block.

## Blockers for the published recipes (from `recipes/<id>/binding_published.json`)

- **R1**:
  - salt, pepper and oil are not sim objects;
  - "season to taste" has no skill;
  - "brush the pan with oil" (prepare_container) has no skill.
- **R2**: oil, salt and za'atar are not sim objects; "season" has no skill; there is no heat level, and the oil-shimmer cue has no skill.
- **R3**:
  - there is no lid (cover), no ice bath or cooling, and no peel step;
  - the sim has **no boiling model**: an egg in a pot of water heats on the same clock as a fried egg (set at 180 s,
    overcooked at 360 s), and the water makes no difference.
- **R4**:
  - salt and "warm water" are not sim objects;
  - plastic wrap, foil, strainer and knife don't exist in the sim;
  - there is no cover and no steaming.
- **R5**: no knife or cut skill (onion sliced into rounds), no cover, and no heat level.

R3–R5 were bound against `scenes/full_pantry.yaml` (one of everything the sim has), so these blockers come from the recipes, not from gaps in the scene.

## The simulator's hard constraints (from its code)

`skills/chefbot_sim_constraints.yaml` is **generated** from the simulator by `dump_constraints.py`. It reads world.py,
timing.yaml, the default kitchen and the skill and tool YAMLs, and records the commit. The binding reads only that file.

| Area | What the code allows |
|---|---|
| Foods | 23 kinds plus "cracked egg": egg, bread, bacon, pancake, sausage, tomato, onion, cheese, butter, milk, water, rice, pasta, steak, hot dog, corn, potato, mushroom, carrot, broccoli, fish, chicken breast, pork chop |
| Object state | a kind, a place, seconds of heat and a cook stage. **No amounts, no preparation state (cut, sliced, melted), no seasoning** |
| Quantities | a count of discrete objects. "1 tsp milk" is the sim's single milk item, and the binding states that as an assumption |
| Where things go (`ACCEPTS`) | burner: pan, pot or kettle only; pan, pot and bowl: foods only; mug: water, milk or coffee; egg cracker: one egg |
| Operations | go_to, align, detect, pick_up, place, open, close, turn_on, turn_off, lower_into, lift_out, squeeze, release, stir, pour, wait, plus timers |
| Gadgets | crack = put the egg in the **egg cracker**, lower it over a bowl or pan, squeeze, then empty the shell. The whisk is **electric** (squeeze to run; lifting it out while running splatters). A spoon stirred in a bowl beats eggs at 0.4× the whisk's rate |
| Cooking | food heats only in cookware on a lit burner (or in a powered toaster or microwave). Stages are per kind, for example cracked egg: set at 120 s, overcooked at 300 s. "Scrambled" needs ≥ 60 s of stirring while hot |
| Ordering | **an empty lit burner turns itself off after 30 s**. The sim doesn't model preheating, so the binding lights the burner right before the food goes in. **One gripper** (the binding stages the spatula on the stove) |
| Scene | each fixture holds width / 0.25 m objects (fridge 3, counters 5). The binding blocks a scene that overfills a fixture |

### Where `chefbot_sim.yaml` and `chefbot_sim.json` disagree with the code

I documented these mismatches but didn't edit either file, because the checker uses them.

- `chefbot_sim.yaml` cites `chefbot/agent/tools/registry.py` and `chefbot/tasks/` on feat/recipe-planning. The robot tools
  are now `chefbot/skills/*/robotapi_v1` and `chefbot/tools/*`.
- `beat` is listed as "electric whisk only", but a spoon stirred in a bowl also beats cracked eggs.
- `mix` is listed as "supported", but the sim records no "mixed" state, except that cracked eggs become beaten. Mixing two foods can't be checked.
- `melt` is listed as partial, but there is no melted state: butter just follows the default cook stages (cooked at 180 s, burnt at 420 s).
- `cook` says "stovetop pan only", but the pot and kettle are also cookware. Neither file mentions that there's no boiling model and no heat levels.
- The profile can't express gadget requirements (the egg cracker), the 30 s empty-burner rule, the single gripper or fixture slots.
  The binding enforces them.
- `chefbot_sim.json` (the recipe-side kitchen fixture):
  - its staples salt, pepper and olive oil are not sim objects;
  - amounts like "100 g" and "500 ml" can't be represented;
  - it says "nonstick pan" where the sim has `pan`, and "whisk" where the sim's whisk is electric;
  - an "onion state" isn't a sim field;
  - it lacks the egg cracker, pot, plate, spoon and trash can.

### Simulator issues for the ChefBot team (not fixed here)

1. `World.add` doesn't reject a full fixture. A 4th object in the fridge gets a NaN position and is never detected.
   I hit this with 3 eggs and milk.
2. In `ACCEPTS`, `"bowl"` appears twice, and the second entry (FOOD) drops `eggshell`. The cracker's own error message
   says to "pour it into ... a scraps bowl", which the bowl then refuses.
3. A whole, uncracked `egg` placed in a pan fries to `set` (the fried_egg job does this). The binding always cracks first.

## What the binding does (`recipe_ir/to_sim.py`)

1. **Ingredients**:
   - each must be a sim kind. The kind's words must end the name, and the other words must be neutral modifiers:
     "large eggs" is egg, "peanut butter" is **not** butter, "green onion" is not onion;
   - the kind must be present in the scene in the needed **count**;
   - a required ingredient that no kept step uses blocks, so nothing is silently dropped.
2. **Containers and tools** map to sim objects: skillet is pan, ramekin is bowl, the whisk is the electric whisk. A
   missing one blocks, and so does one the sim lacks (knife, lid, pastry brush).
3. **Steps** (main path only): crack, transfer, mix, heat, cook, turn_off and wait have rules. **Anything else blocks.**
   Cook steps take a doneness target from the sim's stages. The recipe's cue ("mostly set, a little liquid") or time
   ("2 to 3 minutes") must fall inside the target window, or the step blocks.
4. The output is ChefBot's job format **with** a `symbolic:` block (the initial objects and success rules), plus an op
   script. If anything is blocked, there is no job and no script, and `run_sim.py` refuses it.

## Initial kitchen states (default symbolic kitchen)

- R1, `scenes/scrambled_eggs.yaml`:
  - fridge: egg ×3;
  - counter_1: milk, egg_cracker, bowl, whisk;
  - counter_2: pan, spatula.
  - The milk is on the counter because the fridge has only 3 slots.
- R2, `scenes/fried_egg.yaml`: fridge: egg; counter_1: egg_cracker, bowl; counter_2: pan.

The generated plans are `recipes/<id>/job_adapted.yaml` (the ChefBot job), `script_adapted.json` (the ops), `truth_adapted.json`
(the per-step ground-truth checks) and `binding_*.json` (the full step-to-op trace, assumptions and blockers).

## Commands

```bash
cd recipe_planning
CB=<ChefBot checkout>                    # e.g. ../../mac_chefbot at c5fac1a
# 1. constraints from the simulator code (ChefBot env)
PYTHONPATH=$CB <chefbot venv>/bin/python sim_integration/dump_constraints.py
# 2. recipe checks: IR extraction + checks + handoff (recipe env; cached IR costs $0)
~/.venvs/recipe_agent/bin/python sim_integration/extract.py
# 3. bind published + adapted variants + negative cases (no simulator)
~/.venvs/recipe_agent/bin/python sim_integration/bind.py
# 4. run in the symbolic simulator; blocked bindings are refused before a scene is built
cd sim_integration && PYTHONPATH=$CB <chefbot venv>/bin/python run_sim.py --all     # -> sim_results.json
# 5. coverage count over the whole corpus (model-free)
~/.venvs/recipe_agent/bin/python sim_integration/census.py
# tests (recipe env): tests/test_to_sim.py
```

## Coverage: which missing capability blocks the most recipes (`census.py`, `census.json`)

`census.py` is a model-free pre-screen of all 2,999 catalog recipes, not an IR-validated count. It uses the binding's food rule and the
generated constraints.

- **14** recipes need only sim foods (seasoning and oil are counted separately). **0** pass as published.
  R1, R3 and R4 are among the 14; R1 runs only adapted, and R3 and R4 block.
- I couldn't reproduce the "23 candidates" figure. 23 is the number of sim **food kinds**.
- Among those 14, capabilities they mention: season 12, cut 9, oil/fat 9, oven/bake 7, cover 3, chill 3, drain 2.
- Recipes that need nothing else once a capability is added:

  | Added | Recipes |
  |---|---|
  | cut | 1 |
  | season | 1 |
  | cut + season | 2 |
  | cut + season + oil | 4 |
  | cut + season + oil + oven | 7 |

- **The binding limit is the food list.** Missing kinds, by how many recipes mention them: garlic 852, sugar ~750
  (several spellings), flour ~500, baking powder 328, lemon/lemon juice 374, ginger 191, soy sauce 179. 77 recipes are short
  of exactly one food kind.
- Conclusion for prioritising: on this corpus a cut skill alone changes almost nothing. Cut only matters together with
  seasoning, oil as an object, and more food kinds. Seasoning (salt and pepper as objects plus a season skill) is
  mentioned most often among the recipes that are otherwise close.

## A simulated cut skill: what it would need before it counts as supported

It counts as supported only once it's implemented in ChefBot and its tests pass. Then `dump_constraints.py` picks it up and the binding
gets a `cut` rule; no checker is loosened. The spec should define:
- which kinds it can cut;
- the states it produces (sliced, chopped, …), as world state that `describe()` prints;
- its preconditions (knife held, food on a board or plate, …) and its duration;
- the ground-truth line that proves success.

It would be labeled an abstracted simulation skill, separate from the real robot's capabilities.

## Known limits

- The policy is scripted, so this tests the plan and its sim binding, not an LLM agent's ability to carry it out. It
  uses only the robot's own clock and its own stirring count; ground truth is used only by the step checks and the final
  success rules.
- Cook timing in R1 overshot its 150 s aim (213 s) because of the walk to the burner knob. It stayed inside the `set`
  window (120–300 s).
- The binding's name rule is conservative ("broccoli florets" and "cherry tomatoes" don't bind), so coverage is under-counted
  rather than over-counted.
- No noise or failure injection was used (`noise=off`, seed 0).
