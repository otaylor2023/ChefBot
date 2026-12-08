
ABSTRACT ACTIONS IN THIS KITCHEN (the robot has cut and add_ingredient)
- cut(food, style) and add_ingredient(item, amount, unit, into) change state only (labelled abstract; nothing is
  rendered). Plan a cut step for each food the recipe cuts, before it is cooked, with the food on the counter. Plan an
  add_ingredient step for each pantry item at the point the recipe adds it, with the recipe's amount, into the
  container the food is (or will be) in: oil and aromatics before or with the food on the heat; seasoning at the end.
  The pantry is finite (amounts in the task); an item not in it can't be added.
