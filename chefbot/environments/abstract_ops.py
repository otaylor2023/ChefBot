"""Abstract cooking actions: state changes the simulator has no physics for, kept apart from physical ones.

Two actions (the chefbot_abstract library; a job turns them on with an `abstract:` section):

  cut(food, style)                    a modelled food's PREPARATION STATE becomes cut (diced, sliced, ...).
  add_ingredient(item, amount, unit, into)
                                      a measured amount of a PANTRY item leaves the pantry and goes into a pan,
                                      saucepan, bowl or plate.

What is physical and what is not (both actions):
  physical   the robot drives and aligns to the target like any other skill; the robot layer refuses unless the
             base is at rest, the target is within arm reach and the gripper is empty (robot/robot.py
             _run_abstract). The arm then holds still for a moment. Nothing else moves.
  abstract   the change itself. No knife, no pieces, no bottle, no liquid: the meshes are unchanged and nothing new
             is rendered. The change exists only in this state, reported as facts that say "abstract".

The pantry is explicit and finite: only the items the job lists, each with an amount; adding takes from it and
fails when it runs short. A pantry item is an ordinary recipe ingredient (dietary checks see it as any other);
"abstract" says only how it is represented here.

Pantry items reach the food through its container: what is added to a container is mixed into the food in it when
that food is heated there (the item is then "cooked in"), stirred there, or served on a plate it was added to.
An item added to a container no food ever shares stays in the container and is not in the dish.

Facts (same text format as the kitchen's other facts; success rules are regexes over them):
  <food>: cut (<style>, abstract)
  <food>: with <item> (<amount> <unit>, cooked in | mixed in raw, abstract)
  <container>: contains <item> (<amount> <unit>, abstract, not in any food yet)
  pantry: <item> <left> <unit> left of <stock> (abstract)
  dish needs <item> <amount> <unit>[ cooked in]: met | short (<got>) | missing  -- per requirement the job states,
      counted over the foods on the plate (the served dish)
  dish needs <food> cut (<style>): met | missing
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Units an agent may pass -> (base unit, factor). Pantry amounts are in a base unit: ml, g or count.
UNITS = {
    "ml": ("ml", 1.0), "l": ("ml", 1000.0), "tsp": ("ml", 4.929), "teaspoon": ("ml", 4.929), "tbsp": ("ml", 14.787),
    "tablespoon": ("ml", 14.787), "cup": ("ml", 236.6),
    "g": ("g", 1.0), "kg": ("g", 1000.0), "oz": ("g", 28.35),
    "count": ("count", 1.0), "clove": ("count", 1.0), "piece": ("count", 1.0),
}
PINCH = {"ml": 0.3, "g": 0.35}          # "pinch" (to taste): this much of a ml or g item; not for counted items
CUT_STYLES = ("chop", "dice", "slice", "mince", "cube", "halve", "quarter", "julienne", "grate", "shred", "wedge", "cut")
DESTINATIONS = ("pan", "pot", "saucepan", "bowl", "plate")
_EPS = 1e-6


@dataclass
class View:
    """What the kitchen knows right now, for the checks: modelled foods and their labels, where everything is
    (name -> (relation, holder), relation "held" / "on" / "inside"), cook stages, which containers are heating, the
    container being stirred, covered cookware, and every object's label (to tell containers from foods)."""

    foods: dict[str, str]
    where: dict[str, tuple[str, str]]
    stage: dict[str, str]
    heating: set[str] = field(default_factory=set)
    stirring: str | None = None
    covered: set[str] = field(default_factory=set)
    labels: dict[str, str] = field(default_factory=dict)


class AbstractError(ValueError):
    """An abstract action refused: .code is the status the agent sees."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Item:
    name: str
    amount: float            # in stock now
    stock: float             # at the start
    unit: str                # ml | g | count
    form: str | None = None  # e.g. "minced": how it was prepared before the run (an initial preparation assumption)


class AbstractKitchen:
    """The abstract state of one RoboCasa episode, from the job's `abstract:` section:

        abstract:
          pantry:   {olive oil: {amount: 30, unit: ml}, garlic: {amount: 2, unit: count, form: minced}, ...}
          require:  # what the served dish must contain (the converter writes these from the recipe)
            add: [{item: olive oil, amount: 15, unit: ml, cooked: true}, ...]
            cut: [{food: tomato, style: dice}, ...]
    """

    def __init__(self, spec: dict | None):
        spec = spec or {}
        self.pantry: dict[str, Item] = {}
        for name, it in (spec.get("pantry") or {}).items():
            unit = str(it.get("unit", "count"))
            if unit not in ("ml", "g", "count"):
                raise ValueError(f"pantry {name}: unit must be ml, g or count, not {unit!r}")
            amount = float(it["amount"])
            if amount < 0:
                raise ValueError(f"pantry {name}: negative amount")
            self.pantry[_key(name)] = Item(_key(name), amount, amount, unit, it.get("form"))
        req = spec.get("require") or {}
        self.require_add = [dict(r, item=_key(r["item"])) for r in req.get("add") or []]
        self.require_cut = list(req.get("cut") or [])
        self.cut_state: dict[str, str] = {}                   # food -> style
        self.contents: dict[str, dict[str, float]] = {}       # container -> {item: amount (base unit)}
        self.mixed: dict[str, dict[str, dict]] = {}           # food -> {item: {amount, cooked}}
        self.log: list[dict] = []                             # every change, in order (the trace's evidence)

    # -- actions ---------------------------------------------------------------------------------------------

    def cut(self, food: str, style: str, view: View, now: float = 0.0) -> str:
        style = (style or "").lower().strip()
        if style not in CUT_STYLES:
            raise AbstractError("invalid_arguments", f"style must be one of {', '.join(CUT_STYLES)}")
        if food not in view.foods:
            what = view.labels.get(food)
            raise AbstractError("not_food", f"{food} is {'a ' + what if what else 'not in this kitchen'}, not a food to cut")
        rel, holder = view.where.get(food, ("", ""))
        if rel == "held":
            raise AbstractError("held", f"the {food} is in the gripper: put it down on the counter, a plate or a bowl first")
        if holder in view.heating:
            raise AbstractError("heating", f"the {food} is in the {holder}, which is on the heat: cut it before it cooks")
        if view.stage.get(food, "raw") != "raw":
            raise AbstractError("cooked", f"the {food} is already {view.stage[food]}: cut it while it is raw")
        if food in self.cut_state:
            raise AbstractError("already_cut", f"the {food} is already cut ({self.cut_state[food]})")
        self.cut_state[food] = style
        self.log.append({"t": round(now, 1), "action": "cut", "food": food, "style": style})
        return f"ABSTRACT cut: the {food} is now cut ({style}); no knife and no pieces are rendered, only its state changed"

    def add(self, item: str, amount: float, unit: str, into: str, view: View, now: float = 0.0) -> str:
        key = _key(item)
        it = self.pantry.get(key)
        if it is None:
            have = ", ".join(sorted(self.pantry)) or "nothing"
            raise AbstractError("missing_ingredient", f"no {item} in the pantry (it has: {have})")
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            raise AbstractError("invalid_arguments", "amount must be a number") from None
        if amount <= 0:
            raise AbstractError("invalid_arguments", "amount must be more than 0")
        base = self.to_base(amount, unit, it)
        label = view.labels.get(into, "")
        if label not in DESTINATIONS:
            raise AbstractError("invalid_destination",
                                f"{into} is {('a ' + label) if label else 'not in this kitchen'}: add into a pan, pot, "
                                "saucepan, bowl or plate")
        if view.where.get(into, ("", ""))[0] == "held":
            raise AbstractError("invalid_destination", f"the {into} is in the gripper: put it down first")
        if into in view.covered:
            raise AbstractError("invalid_destination", f"the {into} is covered: uncover it first")
        if base > it.amount + _EPS:
            raise AbstractError("insufficient_quantity",
                                f"not enough {key}: asked {_fmt(base)} {it.unit}, {_fmt(it.amount)} {it.unit} left")
        it.amount -= base
        box = self.contents.setdefault(into, {})
        box[key] = box.get(key, 0.0) + base
        self.log.append({"t": round(now, 1), "action": "add", "item": key, "amount": base, "unit": it.unit, "into": into,
                         "left": it.amount})
        return (f"ABSTRACT add: {_fmt(base)} {it.unit} of {key}{' (' + it.form + ')' if it.form else ''} is now in the "
                f"{into}; {_fmt(it.amount)} {it.unit} left in the pantry. Nothing is rendered; it mixes into the food "
                f"in the {into} when that food is heated, stirred, or served there")

    def to_base(self, amount: float, unit: str, it: Item) -> float:
        u = (unit or "").lower().strip()
        u = {"pinches": "pinch", "cloves": "clove", "pieces": "piece", "cups": "cup", "teaspoons": "teaspoon",
             "tablespoons": "tablespoon"}.get(u, u)
        if u == "pinch":
            if it.unit not in PINCH:
                raise AbstractError("invalid_arguments", f"{it.name} is counted ({it.unit}): give a count, not a pinch")
            return amount * PINCH[it.unit]
        if u not in UNITS:
            raise AbstractError("invalid_arguments", f"unit {unit!r}: use one of {', '.join(sorted(UNITS))} or pinch")
        base, factor = UNITS[u]
        if base != it.unit:
            raise AbstractError("invalid_arguments", f"{it.name} is measured in {it.unit}, not {unit}")
        return amount * factor

    # -- time ------------------------------------------------------------------------------------------------

    def update(self, view: View) -> None:
        """Mix what was added into the food that shares its container: heated there (cooked in), stirred there,
        or on a plate. A food already carrying an item becomes "cooked in" while it is heated with it."""
        for food in view.foods:
            holder = view.where.get(food, ("", ""))[1]
            if holder in view.heating:
                for rec in self.mixed.get(food, {}).values():
                    rec["cooked"] = True
        for box, items in list(self.contents.items()):
            if not items:
                continue
            inside = [f for f in view.foods if view.where.get(f, ("", ""))[1] == box and view.where[f][0] != "held"]
            if not inside:
                continue
            heated = box in view.heating
            if not (heated or view.stirring == box or view.labels.get(box) == "plate"):
                continue
            for item, amount in items.items():
                for food in inside:          # each food in the container shares the whole amount (a coating)
                    rec = self.mixed.setdefault(food, {}).setdefault(item, {"amount": 0.0, "cooked": False})
                    rec["amount"] += amount / len(inside)
                    rec["cooked"] = rec["cooked"] or heated
            self.contents[box] = {}

    # -- facts -----------------------------------------------------------------------------------------------

    def facts(self, view: View) -> list[str]:
        out = []
        for food, style in sorted(self.cut_state.items()):
            out.append(f"{food}: cut ({style}, abstract)")
        for food, items in sorted(self.mixed.items()):
            for item, rec in sorted(items.items()):
                unit = self.pantry[item].unit
                out.append(f"{food}: with {item} ({_fmt(rec['amount'])} {unit}, "
                           f"{'cooked in' if rec['cooked'] else 'mixed in raw'}, abstract)")
        for box, items in sorted(self.contents.items()):
            for item, amount in sorted(items.items()):
                out.append(f"{box}: contains {item} ({_fmt(amount)} {self.pantry[item].unit}, abstract, not in any food yet)")
        for item in sorted(self.pantry.values(), key=lambda i: i.name):
            out.append(f"pantry: {item.name} {_fmt(item.amount)} {item.unit} left of {_fmt(item.stock)} (abstract)")
        out += self.requirement_facts(view)
        return out

    def requirement_facts(self, view: View) -> list[str]:
        served = [f for f in view.foods if view.labels.get(view.where.get(f, ("", ""))[1]) == "plate"]
        out = []
        for r in self.require_add:
            item, need, cooked = r["item"], float(r["amount"]), bool(r.get("cooked"))
            unit = self.pantry[item].unit if item in self.pantry else r.get("unit", "")
            got = sum(self.mixed.get(f, {}).get(item, {}).get("amount", 0.0) for f in served
                      if not cooked or self.mixed.get(f, {}).get(item, {}).get("cooked"))
            # each food holds its share of what was mixed into its container: the sum is what the dish holds
            head = f"dish needs {item} {_fmt(need)} {unit}{' cooked in' if cooked else ''}"
            if got + _EPS >= need * 0.95:          # measuring by hand: 5% under counts as the amount
                out.append(f"{head}: met ({_fmt(got)} {unit} in the served food)")
            elif got > 0:
                out.append(f"{head}: short ({_fmt(got)} {unit} in the served food)")
            else:
                out.append(f"{head}: missing")
        for r in self.require_cut:
            food, style = r["food"], r.get("style")
            ok = self.cut_state.get(food) and (style is None or self.cut_state[food] == style)
            out.append(f"dish needs {food} cut ({style or 'any'}): {'met' if ok else 'missing'}")
        return out


def _key(name: str) -> str:
    return " ".join(str(name).lower().replace("_", " ").split())


def _fmt(x: float) -> str:
    return f"{round(x, 2):g}"  # as the job's rules state it (recipe_ir/to_robocasa.py rounds to 0.01)
