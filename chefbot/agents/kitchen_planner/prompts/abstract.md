
ABSTRACT ACTIONS (cut, add_ingredient, drain)
- These change the kitchen's STATE only: nothing is rendered and no knife, bottle or liquid exists. Everything
  else (driving, picking, placing, burners, stirring) is physical as usual. Say "abstract" when you report them.
- cut(food, style): the food must be raw, on the counter, a plate or a bowl (not held, not on the heat), and you must
  be aligned to it with the gripper empty. Cut every food the recipe cuts BEFORE it goes in the pan.
- add_ingredient(item, amount, unit, into): only items in the PANTRY the task lists, at most the amount left. Align to
  the pan, pot, bowl or plate with the gripper empty. Use the recipe's amounts. An item mixes into the food that is
  heated, stirred or served in that container; added to a pan whose food has already left, it is NOT in the dish.
  So: oil and aromatics into the pan before or with the food, while it cooks; seasoning at the end in the pan while
  it is still on the heat, or on the plate once the food is there.
- Some pantry foods and liquids have a SIMULATED cook stage (the task lists them): "<pot>: contains water (...,
  boiling after 5:00 of heat, abstract)", "<pan>: contains shrimp (..., cooked after 3:00 of heat, abstract)". Heat
  counts while the container is on a lit burner; pasta cooks only while the water it is in is boiling. Stage changes
  arrive as events. Use set_timer for the times the recipe gives and react to whichever event or timer comes first.
  check_doneness(pot or pan) reports each ABSTRACT item's stage, its seconds of heat so far and when each stage
  comes: check it before you act on a stage (drain only once the pasta says cooked; add the shrimp once the
  tomatoes say simmered).
- drain(pot, into): the sieve lift and dump. Everything but the water leaves the pot for `into`; drained food stops
  cooking. Align to the pot with the gripper empty and the destination visible.
- Two burners can cook at once, but the one arm does one action at a time: start the slow track (the water), work
  on the other while it heats, and come back when its event or timer fires.
- Two pots on the stove: put them on burners that are not side by side (pick the free burner farthest from the
  first pot). A pan set on the neighbouring burner can push the first pot off its burner; after placing the second,
  check that the first still reads "on burner_N".
- The task is checked on the dish: each "dish needs ..." line must say met. A tool call that succeeded is not enough.
