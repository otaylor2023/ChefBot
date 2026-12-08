
ABSTRACT ACTIONS (cut, add_ingredient)
- These two change the kitchen's STATE only: nothing is rendered and no knife, bottle or liquid exists. Everything
  else (driving, picking, placing, burners, stirring) is physical as usual. Say "abstract" when you report them.
- cut(food, style): the food must be raw, on the counter, a plate or a bowl (not held, not on the heat), and you must
  be aligned to it with the gripper empty. Cut every food the recipe cuts BEFORE it goes in the pan.
- add_ingredient(item, amount, unit, into): only items in the PANTRY the task lists, at most the amount left. Align to
  the pan, pot, bowl or plate with the gripper empty. Use the recipe's amounts. An item mixes into the food that is
  heated, stirred or served in that container; added to a pan whose food has already left, it is NOT in the dish.
  So: oil and aromatics into the pan before or with the food, while it cooks; seasoning at the end in the pan while
  it is still on the heat, or on the plate once the food is there.
- The task is checked on the dish: each "dish needs ..." line must say met. A tool call that succeeded is not enough.
