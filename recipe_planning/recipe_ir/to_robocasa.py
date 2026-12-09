"""A selected recipe (the UI's handoff_<id>.json) -> a RoboCasa job for ChefBot's executor, or the reasons it can't be one.

The RoboCasa capability profile (skills/chefbot_robocasa.yaml, generated from ChefBot's library) decides what the
kitchen has. Three outcomes per recipe item, kept apart:

  exact       the item is in RoboCasa as the recipe names it (large eggs -> egg)
  adaptation  a LABELLED change the adapted variant makes: one of each food, a seasoning/fat/garnish left out, a generic
              stand-in (Pecorino -> cheese), a tool stand-in (fork -> whisk), a step it can't do that doesn't change
              what the dish is (season, grease, cover a pan). The user reviews these before running.
  blocker     a HARD requirement RoboCasa can't meet: a main ingredient it has no model for, a liquid, a cut (dice,
              chop, slice: nothing turns into pieces), a step with no action (knead, blend, drain), missing equipment.

original.compatible: the published recipe runs as written (no adaptation, no blocker) -- almost never in RoboCasa.
adapted.compatible: the adapted variant runs (no blocker). Only then is a job written. Nothing is dropped silently:
every recipe line and step appears in `mapping` / `steps` with what happened to it.

ABSTRACT mode (a profile with `mode: abstract`, skills/chefbot_robocasa_abstract.yaml): two more outcomes, labelled
abstract everywhere. An ingredient with no model that is in the profile's FINITE pantry is kept as a measured
abstract addition (scaled to the one portion RoboCasa cooks; more than the pantry holds is a blocker; not in it is
a blocker, never an omission). A cut of a modelled food is kept as an abstract cut the served dish must show. A cut
of a pantry item the pantry holds already prepared (minced garlic) is an initial preparation assumption. A step
whose verb is unrecognised ("other") is a note only when it is not an action (capability.is_non_action, or an
ingredient line repeated in the instructions); otherwise it blocks as an unrecognised action.

Pure data in, data out; no LLM, no network, no chefbot import (the job is the YAML that chefbot/scripts/cook.py --job
and the viewer's /api/start read; the format is chefbot/scripts/web_job.py's build_job, robocasa section).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from recipe_ir.to_sim import NEUTRAL, kind_of_food

SKILLS = Path(__file__).resolve().parents[1] / "skills"
PROFILE = SKILLS / "chefbot_robocasa.yaml"

# Left out of the adapted variant (labelled), never a blocker: RoboCasa has no salt, spices, herbs or oils.
SEASONINGS = re.compile(r"\b(salt|pepper(?:corns?)?|za['\s]?atar|paprika|cumin|chil(?:i|li|e) (?:flakes|powder)|red pepper flakes|"
                        r"oregano|thyme|basil|parsley|chives|dill|cilantro|coriander|rosemary|sage|nutmeg|cinnamon|"
                        r"garlic powder|onion powder|seasoning|spices?|herbs?|sumac|turmeric|cayenne|mint)\b", re.I)
FATS = re.compile(r"\b(oil|butter|ghee|cooking spray|lard|margarine)\b", re.I)
LIQUIDS = re.compile(r"\b(water|milk|cream|stock|broth|wine|vinegar|juice|sauce|syrup)\b", re.I)
# a stand-in must play the same part: these look like "<modifier> <kind>" but are different foods
NOT_A_STAND_IN = {"sweet potato", "cream cheese", "green onion", "spring onion", "plant milk", "egg white", "egg yolk",
                  "bread crumb", "corn starch", "cornstarch", "tomato paste", "tomato sauce", "corn tortilla"}
EQUIPMENT = {  # recipe equipment word -> (RoboCasa thing, is it a stand-in)
    "stovetop": ("stovetop", False), "stove": ("stovetop", False), "burner": ("stovetop", False),
    "oven": ("oven", False), "microwave": ("microwave", False), "toaster": ("toaster", False), "fridge": ("fridge", False),
    "pan": ("pan", False), "skillet": ("pan", False), "frying pan": ("pan", False), "nonstick pan": ("pan", False),
    "saucepan": ("saucepan", False), "pot": ("saucepan", True), "large pot": ("saucepan", True),
    "pasta pot": ("saucepan", True), "stockpot": ("saucepan", True), "sauce pan": ("pan", False),
    "sauté pan": ("pan", False), "saute pan": ("pan", False), "wide sauté pan": ("pan", False),
    "bowl": ("bowl", False), "mixing bowl": ("bowl", False), "plate": ("plate", False), "serving plate": ("plate", False),
    "whisk": ("whisk", False), "fork": ("whisk", True), "wooden spoon": ("wooden_spoon", False),
    "spatula": ("wooden_spoon", True), "spoon": ("wooden_spoon", True),
}
CUT_TOOLS = {"knife", "chef's knife", "cutting board", "grater", "box grater", "peeler"}
LIDS = {"lid", "pot lid", "flat lid", "saucepan lid"}
# unsupported verbs whose step can be left out without changing what the dish is (labelled adaptation)
OMITTABLE_VERBS = {"season", "garnish", "prepare_container", "cover", "uncover", "measure", "portion", "cool"}
# unsupported verbs that block: the dish needs the change they make
BLOCKING_VERBS = {"cut", "knead", "shape", "blend", "drain", "melt", "other"}
FORM_ONLY_CUTS = {"grate", "shred"}
# abstract mode: a cut word in an ingredient line or step -> the style abstract_ops.cut takes
CUT_STYLE = [(r"\bmince", "mince"), (r"\bdic(e|ed|ing)\b", "dice"), (r"\bchop", "chop"), (r"\bslic", "slice"),
             (r"\bcub(e|ed|es)\b", "cube"), (r"\bhalv", "halve"), (r"\bquarter", "quarter"), (r"\bjulienn", "julienne"),
             (r"\bgrat", "grate"), (r"\bshred", "shred"), (r"\bwedges?\b", "wedge"), (r"\bcut\b", "cut")]
STYLE_OF = {"chop": "chop", "dice": "dice", "slice": "slice", "mince": "mince", "cube": "cube", "halve": "halve",
            "quarter": "quarter", "julienne": "julienne", "grate": "grate", "shred": "shred", "wedge": "wedge"}
PINCH = {"ml": 0.3, "g": 0.35}       # environments/abstract_ops.py PINCH: "to taste" and "a pinch" are one pinch
NOTE_STEP = re.compile(r"^\s*(?:serve|enjoy|store|leftovers|note|tip|best|reheat|the timing|this (?:will|should)|"
                       r"it (?:will|should)|they (?:will|should)|you (?:can|may|will|should)|if you|when .* (?:is|are) done|"
                       r"gather|set aside|be careful|do not|don.t)\b", re.I)
# Optional in the recipe only when the line says the whole item is optional; "(plus more if desired)" makes only the
# extra optional, so the stated amount is required.
OPTIONAL_LINE = re.compile(r"\boptional\b|\bif (?:you )?(?:like|desired|using|wanted)\b|\bfor (?:serving|garnish)\b", re.I)
EXTRA_ONLY = re.compile(r"\bplus (?:more|extra)\b|\bmore (?:if|to|for)\b|\bextra (?:if|to|for)\b", re.I)
# Preparation verbs the IR leaves as "other": with a kept food named, an initial preparation assumption (labelled),
# as a pre-cut is; never a silent pass.
PREP_VERBS = re.compile(r"\b(peel(?:ed)?|rinse[d]?|wash(?:ed)?|trim(?:med)?|pat(?:ted)? dry|core[d]?|stem(?:med)?|"
                        r"hull(?:ed)?|scrub(?:bed)?)\b", re.I)
# abstract mode: an ingredient a container starts with ("salt for the pasta water (already in the pot)"): an initial
# preparation assumption, never added by the robot
STARTS_IN = re.compile(r"\balready in the (?:pot|pan|water)\b|\bpre-?(?:mixed|salted) (?:in|into) the (?:pot|water)\b", re.I)
# abstract mode: the recipe serves the dish in its cooking pan (no plating)
SERVE_IN = re.compile(r"\bserve (?:it |them )?(?:in|from|straight from) the (pan|skillet|pot)\b", re.I)
WATER_POT = re.compile(r"\b(?:salted |pasta )?water\b.{0,60}\b(?:boil|simmer)\w*|\b(?:boil|bring)\w*\b.{0,60}\bwater\b", re.I)
SIEVES = {"sieve", "mesh sieve", "long-handled mesh sieve", "colander", "strainer", "pasta sieve", "spider strainer"}
HOLDING_VESSEL = re.compile(r"\b(ramekin|small dish|cup)\b", re.I)  # an egg cracked into these first, then slid in  # cheese grated over / into a dish: RoboCasa uses the piece whole (labelled)


def load_profile(path: Path = PROFILE) -> dict:
    return yaml.safe_load(path.read_text())


def _slug(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")[:48]


def _food_kind(name: str, foods: list[str]) -> tuple[str | None, bool]:
    """(kind, stand_in). Exact: kind ends the name and the rest is neutral. Stand-in: kind ends the name, the rest is
    a variety or brand word (Pecorino cheese -> cheese), and the whole is not a different food (sweet potato)."""
    k = kind_of_food(name, foods)
    if k:
        return k, False
    words = re.findall(r"[a-z'\-]+", name.lower())
    low = " ".join(words)
    for kind in sorted(foods, key=lambda f: -len(f.split())):
        if (low.endswith(kind) or low.endswith(kind + "s")) and not any(n in low for n in NOT_A_STAND_IN):
            return kind, True
    return None, False


def _cut_style(text: str) -> str | None:
    t = (text or "").lower()
    return next((st for rx, st in CUT_STYLE if re.search(rx, t)), None)


def _pantry_item(name: str, pantry: dict) -> tuple[str | None, bool]:
    """(pantry item, stand_in) for a recipe ingredient name: the item or one of its aliases exactly (exact), or a
    name that ends with the item (a variety of it: a labelled stand-in)."""
    low = " ".join(re.findall(r"[a-z'\-]+", (name or "").lower()))
    for item, it in pantry.items():
        names = [item] + [a.lower() for a in it.get("aliases") or []]
        if low in names or low + "s" in names or low + "es" in names:
            return item, False
    for item in sorted(pantry, key=lambda i: -len(i)):
        if low.endswith(item) or low.endswith(item + "s"):
            return item, True
    return None, False


def _pantry_phrase(line: str, kind: str, pantry: dict) -> str | None:
    """A pantry item whose name (or alias) is a phrase in the ingredient line and contains the modelled food's word:
    '400 g crushed tomatoes' is the pantry's canned crushed tomatoes, not a fresh tomato."""
    low = (line or "").lower()
    best = None
    for item, it in pantry.items():
        for n in [item] + [a.lower() for a in it.get("aliases") or []]:
            if kind in n and n != kind and re.search(rf"\b{re.escape(n)}\b", low) and (best is None or len(n) > len(best[1])):
                best = (item, n)
    return best[0] if best else None


def _mentions(text: str, words: list[str]) -> bool:
    t = (text or "").lower()
    return any(re.search(rf"\b{re.escape(w.lower())}(?:e?s)?\b", t) for w in words if w)


def _op_status(verb: str, style: str | None, verbs: dict) -> tuple[str, str]:
    rule = verbs.get(f"{verb}/{style}") if style else None
    rule = rule or verbs.get(verb) or {"status": "unsupported", "note": "verb outside the profile"}
    return rule.get("status", "unsupported"), rule.get("note") or ""


def convert(handoff: dict, profile: dict | None = None, ops_of=None) -> dict:
    """handoff: a UI handoff_<id>.json. ops_of(text) -> (verbs, {verb: style}) re-derives a step's styles (the
    handoff keeps only verbs); default: the verbs the handoff recorded, no styles."""
    profile = profile or load_profile()
    foods = [f.replace("_", " ") for f in profile["food_with_a_3d_model"]]
    verbs = profile["verbs"]
    rec = handoff.get("recipe") or {}
    source = [str(x) for x in handoff.get("source_steps") or []]   # a supplied recipe's own step sentences
    reqs = handoff.get("requirements") or {}
    adaptations: list[dict] = []
    blockers: list[dict] = []
    mapping: list[dict] = []
    kept: dict[str, list[str]] = {}          # kind -> recipe lines it stands for
    omitted_names: list[str] = []
    abstract = profile.get("mode") == "abstract"
    pantry = ((profile.get("abstract") or {}).get("pantry") or {}) if abstract else {}
    adds: list[dict] = []                    # abstract: {item, line, recipe_amount, unit, words}
    cuts: dict[str, str] = {}                # abstract: food kind -> style
    counts: dict[str, float] = {}            # kept kind -> the recipe's count (portion scaling)
    starts: list[dict] = []                  # abstract: lines already in the pot at the start

    def adapt(kind, subject, change, why):
        adaptations.append({"kind": kind, "subject": subject, "change": change, "why": why})

    def block(kind, subject, why, change_needed):
        blockers.append({"kind": kind, "subject": subject, "why": why, "change_needed": change_needed})

    # -- ingredients
    for ing in reqs.get("ingredients") or []:
        name, line = ing.get("name") or "", ing.get("source_line") or ing.get("name") or ""
        kind, stand_in = _food_kind(name, foods)
        phrase = _pantry_phrase(line, kind, pantry) if abstract and kind else None
        also = []
        if phrase:               # crushed tomatoes (canned, a pantry item) is not a stand-in for a fresh tomato
            also, kind, name = [kind], None, phrase
        elif abstract and kind and _pantry_item(name, pantry) != (None, False) and not _pantry_item(name, pantry)[1]:
            kind = None          # an exact pantry item is not a stand-in for a modelled food
        if abstract and STARTS_IN.search(line):
            starts.append({"line": line, "name": name, "amount": ing.get("amount"), "unit": ing.get("unit")})
            adapt("prep_assumption", line, "in the pot's water at the start, not added by the robot",
                  "initial preparation assumption: the recipe line says it is already there")
            mapping.append({"line": line, "kind": None, "how": "start"})
            continue
        if kind:
            kept.setdefault(kind, []).append(line)
            how = "stand_in" if stand_in else "exact"
            if stand_in:
                adapt("stand_in", line, f"{name} -> RoboCasa '{kind}'", f"RoboCasa has one generic {kind} model")
            amt, unit = ing.get("amount"), (ing.get("unit") or "count")
            if amt is not None and (unit != "count" or float(amt) > 1):
                adapt("quantity", line, f"{amt:g} {unit if unit != 'count' else ''}".strip() + f" -> one {kind}",
                      "RoboCasa spawns one of each food, whatever the recipe asks for")
            if unit == "count" and amt:
                counts[kind] = max(counts.get(kind, 0), float(amt))
            if abstract:
                style = _cut_style(" ".join(ing.get("prep") or []) + " " + line)
                if style:
                    cuts.setdefault(kind, style)
            mapping.append({"line": line, "kind": kind, "how": how})
            continue
        item, item_stand_in = _pantry_item(name, pantry) if abstract else (None, False)
        if item:
            if item_stand_in:
                adapt("stand_in", line, f"{name} -> pantry '{item}'", "the abstract pantry has one item of this kind")
            form = pantry[item].get("form")
            prep = " ".join(ing.get("prep") or [])
            if prep or _cut_style(line):
                adapt("prep_assumption", line, f"{item} is {prep or _cut_style(line)} before the run"
                      + (f" (pantry: {form})" if form else ""),
                      "initial preparation assumption: the pantry holds it already prepared")
            optional = bool(ing.get("optional")) and OPTIONAL_LINE.search(line) is not None \
                and EXTRA_ONLY.search(line) is None
            if ing.get("optional") and not optional:
                adapt("required", line, f"the stated amount of {item} is required; only the extra is optional",
                      "the line says 'plus more', not that the item is optional")
            adds.append({"item": item, "line": line, "amount": ing.get("amount"), "unit": ing.get("unit"),
                         "words": [name, item] + also + [a for a in pantry[item].get("aliases") or []],
                         "optional": optional})
            mapping.append({"line": line, "kind": None, "how": "abstract", "item": item})
            continue
        if ing.get("optional"):
            adapt("omitted", line, "left out (optional in the recipe)", "not in the RoboCasa kitchen")
            how = "omitted"
        elif abstract:
            block("ingredient", line, f"missing: '{name}' has no RoboCasa model and is not in the abstract pantry "
                  f"(it has: {', '.join(sorted(pantry))})", f"{name} in the pantry (a setup change), or a recipe without it")
            how = "blocked"
        elif SEASONINGS.search(name) and not LIQUIDS.search(name):
            adapt("omitted", line, "left out (seasoning)", "RoboCasa has no salt, spices or herbs to add")
            how = "omitted"
        elif FATS.search(name):
            adapt("omitted", line, "left out (cooking fat)", "RoboCasa has no oil or butter; its pans need none")
            how = "omitted"
        elif LIQUIDS.search(name):
            block("ingredient", line, "a liquid: RoboCasa has no water, milk, stock or sauces",
                  "a recipe without it, or a liquid model in RoboCasa")
            how = "blocked"
        else:
            block("ingredient", line, f"no RoboCasa model for '{name}' (it has: {', '.join(foods)})",
                  f"a 3D model for {name} the gripper can hold, or a recipe without it")
            how = "blocked"
        if how == "omitted":
            omitted_names.append(name)
        mapping.append({"line": line, "kind": None, "how": how})
    for kind, lines in kept.items():
        if len(lines) > 1:
            adapt("merged", "; ".join(lines), f"{len(lines)} recipe lines -> one {kind}", "one object per kind")
    abstract_foods = [a["item"] for a in adds if (pantry.get(a["item"]) or {}).get("cook")]
    if not kept and not abstract_foods:
        block("ingredient", rec.get("title") or "recipe", "no ingredient of this recipe is in RoboCasa",
              "a recipe made of RoboCasa foods")

    # -- steps (before equipment: a cut step that blocks makes the knife moot)
    steps, cuts_kept, covers = [], False, False
    for st in handoff.get("steps") or []:
        text = st.get("text") or ""
        if ops_of:   # the handoff's operations (Recipe IR) win; the cues only add styles (dice vs grate)
            cue_ops, styles = ops_of(text)
            ops = st.get("operations") or cue_ops or ["other"]
        else:
            ops, styles = st.get("operations") or ["other"], {}
        rows = [(op, styles.get(op), *_op_status(op, styles.get(op), verbs)) for op in ops]
        bad = [(op, sty, note) for op, sty, status, note in rows if status == "unsupported"]
        partial = [f"{op}{'/' + sty if sty else ''}: {note}" for op, sty, status, note in rows if status == "partial"]
        about_omitted_only = bool(omitted_names) and not any(re.search(rf"\b{re.escape(k)}s?\b", text.lower()) for k in kept) \
            and any(re.search(rf"\b{re.escape(n.split()[-1].lower())}\b", text.lower()) for n in omitted_names)
        status, note = "kept", "; ".join(partial)
        if about_omitted_only:   # supported or not: a step only about what the variant leaves out has nothing to act on
            status, note = "omitted", "only about an ingredient the adapted variant leaves out"
            adapt("step_omitted", f"{st['id']}: {text}", "step left out", note)
            bad = []
        elif HOLDING_VESSEL.search(text) and "crack" in ops:
            vessel = HOLDING_VESSEL.search(text).group(0)
            adapt("tool", f"{st['id']}: {text}", f"crack straight into the cooking vessel, no {vessel}",
                  "RoboCasa cracks the held egg into a pan, pot or bowl; a bowl with food in it spills when carried")
            note = (note + "; " if note else "") + f"no {vessel}: crack into the pan"
            status = "adapted"
        if abstract:
            ab_rows = [f"{op}: ABSTRACT ({n})" for op, sty, stt, n in rows if stt == "abstract"]
            if ab_rows:
                note = "; ".join([note] * bool(note) + ab_rows)
                status = "abstract" if status == "kept" else status
            ing_line = any(text.strip().lower() == (i.get("source_line") or "").strip().lower()
                           for i in reqs.get("ingredients") or [])
            if ing_line:   # an ingredient line repeated as a step: not an instruction (its prep, e.g. "cut into
                #            wedges", is already the food's required cut state, from the ingredient line)
                status, note = "note", "an ingredient line repeated in the instructions"
                steps.append({"id": st.get("id"), "text": text, "operations": ops, "status": status, "note": note,
                              "depends_on": st.get("depends_on") or []})
                continue
            named_kept = [k for k in kept if re.search(rf"\b{re.escape(k)}(?:e?s)?\b", text.lower())]
            pantry_named = [a["item"] for a in adds if _mentions(text, a["words"])]
            for op, sty, n in list(bad):
                if op == "other" and PREP_VERBS.search(text) and named_kept and not ing_line:
                    bad.remove((op, sty, n))
                    verb = PREP_VERBS.search(text).group(1).lower()
                    status, note = "adapted", f"initial preparation assumption: {', '.join(named_kept)} {verb} before the run"
                    adapt("prep_assumption", f"{st['id']}: {text}", f"{', '.join(named_kept)}: '{verb}' done before the run",
                          "initial preparation assumption (as a pre-cut is); not simulated")
                elif op not in BLOCKING_VERBS and pantry_named:
                    bad.remove((op, sty, n))      # a garnish / sprinkle of pantry items: added onto the dish
                    status, note = "abstract", f"{op}: {', '.join(pantry_named)} ADDED onto the dish (abstract)"
                    adapt("abstract", f"{st['id']}: {text}", f"{', '.join(pantry_named)} added (abstract) instead of "
                          f"'{op}'", "an abstract pantry addition keeps the recipe's ingredient")
                elif op == "other" and (ing_line or NOTE_STEP.match(text)):
                    bad.remove((op, sty, n))
                    status, note = "note", ("an ingredient line repeated in the instructions" if ing_line
                                            else "not an action (a tip, a note, or a doneness cue)")
                elif op == "melt" and any(_mentions(text, a["words"]) for a in adds) and not any(
                        re.search(rf"\b{re.escape(k)}s?\b", text.lower()) for k in kept):
                    bad.remove((op, sty, n))      # melting a pantry fat in the pan: it is added to the pan
                    status, note = "abstract", "melt: the fat is ADDED to the pan (abstract); a melted state is not represented"
                    adapt("abstract", f"{st['id']}: {text}", "the fat is added to the hot pan; its melted state is not represented",
                          "abstract pantry item")
            if "cut" in ops:
                named = [k for k in kept if re.search(rf"\b{re.escape(k)}(?:e?s)?\b", text.lower())]
                style = STYLE_OF.get(styles.get("cut") or "") or _cut_style(text) or "cut"
                for k in named:
                    cuts[k] = cuts.get(k) if cuts.get(k) and style == "cut" else style
                if not named and pantry_named:
                    style_txt = _cut_style(text) or "cut"
                    status, note = "adapted", "the pantry item is prepared before the run (initial preparation assumption)"
                    adapt("prep_assumption", f"{st['id']}: {text}", f"{', '.join(pantry_named)}: {style_txt} before the run",
                          "initial preparation assumption: a pantry item is not a RoboCasa object to cut")
            # a physical step (add, mix in) whose only subjects are pantry items: an abstract add, not a robot move
            if status == "kept" and pantry_named and not named_kept and set(ops) <= {"transfer", "mix", "season", "add"}:
                status, note = "abstract", f"{', '.join(pantry_named)} ADDED (abstract): no RoboCasa object to move"
        if bad:
            hard = [(op, sty, n) for op, sty, n in bad if op in BLOCKING_VERBS]
            form_only = [(op, sty) for op, sty, _ in hard if op == "cut" and sty in FORM_ONLY_CUTS]
            if hard and len(form_only) == len(hard):
                named = [k for k in kept if k in text.lower()] or list(kept)
                status, note = "adapted", f"{form_only[0][1]} not possible: the {', '.join(named) or 'food'} is used whole"
                adapt("form", f"{st['id']}: {text}", f"used whole instead of {form_only[0][1]}d", "RoboCasa foods are rigid bodies")
                cuts_kept = True
            elif hard:
                op, sty, n = hard[0]
                status, note = "blocked", f"{op}{'/' + sty if sty else ''}: {n or 'unsupported in RoboCasa'}"
                if op == "other" and abstract:
                    note = "other: an unrecognised action (not a note); needs a skill or a closer reading"
                block("action", f"{st['id']}: {text}", note,
                      "a RoboCasa skill for it (" + ("a cut state and knife skill" if op == "cut" else f"'{op}'") + ")")
            else:
                op, sty, n = bad[0]
                status, note = "omitted", f"{op}: {n or 'unsupported'}; the dish is the same without it"
                adapt("step_omitted", f"{st['id']}: {text}", "step left out", note)
                covers = covers or op in ("cover", "uncover")
        steps.append({"id": st.get("id"), "text": text, "operations": ops, "status": status, "note": note,
                      "depends_on": st.get("depends_on") or []})

    # -- equipment
    equipment = []
    for e in reqs.get("equipment") or []:
        name = (e.get("name") or "").lower()
        if name in EQUIPMENT:
            thing, stand_in = EQUIPMENT[name]
            if stand_in:
                adapt("tool", name, f"{name} -> RoboCasa {thing.replace('_', ' ')}", "the nearest object RoboCasa has")
            equipment.append(thing)
        elif name in CUT_TOOLS and abstract:
            adapt("tool", name, "not needed: cutting is abstract here", "abstract cut (no knife is simulated)")
        elif name in SIEVES and abstract:
            adapt("tool", name, "ABSTRACT: drain() stands in for lifting it out of the pot and tipping it into the pan",
                  "no sieve or water is simulated; the drained state is")
        elif name in CUT_TOOLS:
            if cuts_kept:
                adapt("tool", name, "not needed", "the food is used whole")
            # a cut that blocks is already a blocker; otherwise unused
        elif name in LIDS:
            adapt("tool", name, "no lid", "RoboCasa lids fit a saucepan or pot only; the pan cooks uncovered")
        else:
            block("equipment", name, f"RoboCasa has no {name}", f"a {name} in RoboCasa, or a recipe without it")
    for st in steps:  # cookware a step names but the recipe's equipment list missed
        for word, (thing, _) in EQUIPMENT.items():
            if re.search(rf"\b{re.escape(word)}\b", st["text"].lower()) and thing in ("pan", "saucepan", "bowl", "plate"):
                equipment.append(thing)
    equipment = sorted(set(equipment))

    abstract_req = None
    if abstract:
        heated_steps = [i for i, s_ in enumerate(steps) if set(s_["operations"]) & {"heat", "cook", "bake"}
                        and s_["status"] not in ("omitted", "note", "blocked")]
        servings = (rec.get("servings") or None)
        main = max(counts.items(), key=lambda kv: kv[1]) if counts else None
        if not kept:     # nothing modelled sets a portion: the whole recipe, as written
            factor, why = 1.0, None
            adapt("portion", "abstract amounts", "the whole recipe as written"
                  + (f" ({float(servings):g} servings)" if servings else "") + ": no amount scaled",
                  "every ingredient is an abstract pantry item, so nothing forces RoboCasa's one portion")
        elif main and main[1] > 1:
            factor, why = 1 / main[1], f"{main[1]:g} {main[0]} -> 1 {main[0]}"
        elif servings and float(servings) > 1:
            factor, why = 1 / float(servings), f"the recipe serves {float(servings):g} -> 1 portion"
        else:
            factor, why = 1.0, "one portion as written"
        req_add, cook_tables = [], {}
        for a in adds:
            if a["optional"] and kept:
                adapt("omitted", a["line"], "left out (optional in the recipe)", "the recipe line says it is optional")
                continue
            if a["optional"]:
                adapt("required", a["line"], "kept: optional in the recipe, and in the pantry",
                      "the whole recipe is cooked as written")
            sibling = next((n for n, x in pantry.items() if x.get("count_of") == a["item"]), None)
            if a["unit"] == "count" and a["amount"] and pantry[a["item"]]["unit"] != "count" and sibling:
                adapt("stand_in", a["line"], f"{a['item']} counted -> pantry '{sibling}'", "the recipe counts it")
                a = dict(a, item=sibling, words=a["words"] + [sibling])
            it = pantry[a["item"]]
            unit = it["unit"]
            if a["amount"] is None:
                need, how = PINCH.get(unit, 1.0), "to taste -> 1 pinch"
            elif a["unit"] == "count" and unit in PINCH:      # "1 pinch salt" parses as a count
                need, how = PINCH[unit] * float(a["amount"]), f"{a['amount']:g} pinch"
            elif a["unit"] == unit or (a["unit"] in (None, "count", "clove", "piece") and unit == "count"):
                need, how = float(a["amount"]) * factor, f"{a['amount']:g} {unit} x {factor:.3g}"
            else:
                block("quantity", a["line"], f"measured in {a['unit']}; the pantry measures {a['item']} in {unit}",
                      "a pantry unit that fits the recipe")
                continue
            need = round(max(need, PINCH.get(unit, 0)), 2)
            if need > float(it["amount"]) + 1e-6:
                block("quantity", a["line"], f"insufficient in the pantry: needs {need:g} {unit} of {a['item']}, it has "
                      f"{float(it['amount']):g} {unit}", "more in the pantry (a setup change), or a smaller portion")
                continue
            first = next((i for i, s_ in enumerate(steps) if _mentions(s_["text"], a["words"])), None)
            cooked = first is not None and any(h >= first for h in heated_steps)
            req_add.append({"item": a["item"], "amount": need, "unit": unit, "cooked": cooked})
            if it.get("cook"):
                cook_tables[a["item"]] = dict(it["cook"])
            adapt("abstract", a["line"], f"ABSTRACT add: {need:g} {unit} of {a['item']} ({how})"
                  + (", cooked in" if cooked else ""), "an abstract pantry item: measured, taken from the finite pantry; "
                  "nothing is rendered")
        if factor != 1.0 and req_add:
            adapt("portion", "abstract amounts", f"scaled x{factor:.3g} to the one portion RoboCasa cooks ({why})",
                  "RoboCasa cooks one of each food")
        req_cut = [{"food": k.replace(" ", "_"), "style": v} for k, v in sorted(cuts.items()) if k in kept]
        for c in req_cut:
            adapt("abstract", c["food"], f"ABSTRACT cut: {c['style']}", "a cut state only; no knife, no pieces")
        abstract_req = {"add": req_add, "cut": req_cut}
        if cook_tables:     # abstract foods with a SIMULATED cook stage (pantry `cook:`), maybe in a pot of water
            liquids = (profile.get("abstract") or {}).get("liquids") or {}
            boils = any(WATER_POT.search(s_["text"]) for s_ in steps)
            drain_steps = [s_ for s_ in steps if "drain" in s_["operations"] and s_["status"] != "blocked"]
            spoiled = set(profile.get("spoiled") or ["burnt", "overcooked"])
            stage_req = []
            for item, table in cook_tables.items():
                good = [k for k, _ in sorted(((k, v) for k, v in table.items() if k != "in"), key=lambda kv: float(kv[1]))
                        if k not in spoiled]
                if good:
                    stage_req.append({"item": item, "stage": good[-1],
                                      **({"drained": True} if drain_steps and table.get("in") == "boiling water" else {})})
            abstract_req["stage"] = stage_req
            abstract_req["cook"] = cook_tables
            if boils and "water" in liquids:
                # no brackets inside the fact's own brackets (world lines are read with their brackets stripped)
                salted = "; ".join(re.sub(r"\s*\(([^)]*)\)", r", \1", x["line"]) for x in starts)
                abstract_req["cook"]["water"] = dict(liquids["water"]["cook"])
                abstract_req["start"] = {"saucepan": {"water": {"amount": 0, "unit": "", "form": "the pot's water"
                                                                + (f", pre-salted: {salted}" if salted else "")}}}
                adapt("prep_assumption", "pasta water", "the pot starts with its water" + (", already salted" if salted else ""),
                      "initial preparation assumption: water is not modelled as an amount; it heats and boils in the pot")
            if drain_steps:
                at = steps.index(drain_steps[0])
                near = " ".join(s_["text"] for s_ in steps[at:at + 3])      # "...dump the pasta in. Stir about 1 min"
                m = re.search(r"\bstir\w*\b[^.]*?(\d+)\s*min", near, re.I)
                for sent in [] if m else source:    # the supplied sentence the drain came from
                    if re.search(r"\b(?:drain|sieve|strainer|colander)\b", sent, re.I):
                        m = re.search(r"\bstir\w*\b[^.]*?(\d+)\s*min", sent, re.I) or m
                abstract_req["combine"] = {"stir_s": 60 * int(m.group(1)) if m else 30}
            for item in cook_tables:
                st_ = ", ".join(f"{k} {int(v) // 60}:{int(v) % 60:02d}" for k, v in cook_tables[item].items() if k != "in")
                adapt("abstract", item, f"SIMULATED cook stages: {st_}"
                      + (" (only while the water boils)" if cook_tables[item].get("in") == "boiling water" else ""),
                      "seconds of heat in a container on a lit burner; a simulation stage, not a food-safety measurement")
        serve = next((m.group(1) for t in [s_["text"] for s_ in steps] + source if (m := SERVE_IN.search(t))), None)
        if serve and not kept:
            abstract_req["serve_in"] = "pan"
            adapt("serve", "serving", "served in the pan it was cooked in (no plate, no scooping)",
                  "the recipe offers serving in the pan; scooping would need a skill RoboCasa has no state for")
    original_ok = not adaptations and not blockers and handoff.get("eligibility") not in ("blocked", "infeasible")
    adapted_ok = not blockers
    out = {
        "recipe": {"title": rec.get("title"), "url": rec.get("url"), "content_hash": rec.get("content_hash"),
                   "candidate_id": handoff.get("candidate_id"), "session": handoff.get("run_id"),
                   "variant_id": handoff.get("variant_id")},
        "setup": {"profile": profile["name"], "profile_version": str(profile.get("version")),
                  "source": profile.get("source")},
        "original": {"compatible": original_ok, "handoff_eligibility": handoff.get("eligibility"),
                     "handoff_blockers": [b.get("explanation") for b in handoff.get("remaining_blockers") or []],
                     "why_not": ([] if original_ok else
                                 [f"{len(adaptations)} change(s) needed"] * bool(adaptations)
                                 + [f"{len(blockers)} hard requirement(s) RoboCasa can't meet"] * bool(blockers))},
        "adapted": {"compatible": adapted_ok, "adaptations": adaptations, "blockers": blockers},
        "mapping": mapping, "steps": steps, "equipment": equipment,
        "mode": "abstract" if abstract else "physical", "abstract": abstract_req,
        "job": None, "job_name": None,
    }
    if adapted_ok:
        out["job_name"] = ("ui_abs_" if abstract else "ui_") + _slug(rec.get("title") or handoff.get("candidate_id") or "recipe")
        out["job"] = build_job(out, profile, handoff)
    return out


def _done_stage(kind: str, profile: dict) -> str | None:
    stages = profile.get("cook_stages_s") or {}
    st = stages.get(kind) or stages.get("default") or {}
    spoiled = set(profile.get("spoiled") or ["burnt", "overcooked"])
    good = [s for s in st if s not in spoiled]
    return good[-1] if good else None


def build_job(conv: dict, profile: dict, handoff: dict) -> dict:
    """The job in web_job.build_job's format (robocasa section), from the converted recipe."""
    models = profile["models"]
    served = sorted({m["kind"] for m in conv["mapping"] if m["kind"]})
    heated = any(set(s["operations"]) & {"heat", "cook", "bake"} for s in conv["steps"] if s["status"] != "omitted")
    cookware = [e for e in conv["equipment"] if e in ("pan", "saucepan")]
    if heated and not cookware:
        cookware = ["pan"]
    utensils = [e for e in conv["equipment"] if e in ("whisk", "wooden_spoon")]
    ab = conv.get("abstract")
    serve_in = (ab or {}).get("serve_in")
    if ab and ab.get("start") and "saucepan" not in cookware:
        cookware.append("saucepan")                      # the pot of water the abstract food boils in
    if ab and ab.get("combine") and "wooden_spoon" not in utensils:
        utensils.append("wooden_spoon")                  # the final stir in the pan
    # crack goes straight into a pan, pot, saucepan or bowl (fixture_actuator.crack_egg); beating needs a bowl
    needs_bowl = "bowl" in conv["equipment"] or any("beat" in s["operations"] for s in conv["steps"] if s["status"] != "omitted")
    obj = lambda k: k.replace(" ", "_")  # noqa: E731
    names = [obj(f) for f in served] + cookware + utensils + (["bowl"] if needs_bowl and not serve_in else []) \
        + ([] if serve_in else ["plate"])
    names = list(dict.fromkeys(names))
    missing = [n for n in names if n not in models]
    if missing:
        raise ValueError(f"no RoboCasa model for {missing} (profile models: {sorted(models)})")
    pat = lambda f: r"(cracked_)?egg(_\d+)?" if f == "egg" else obj(f)  # noqa: E731
    require = [f"{pat(f)}: on plate" for f in served]
    if heated:
        require += [f"{pat(f)}: cook state = {_done_stage(f, profile)}" for f in served if _done_stage(f, profile)]
    if ab:
        require += [rf"dish needs {re.escape(a['item']).replace(chr(92) + ' ', ' ')} {a['amount']:g} {a['unit']}{' cooked in' if a['cooked'] else ''}: met"
                    for a in ab["add"]]
        require += [rf"dish needs {re.escape(c['food']).replace(chr(92) + ' ', ' ')} cut \({c['style']}\): met" for c in ab["cut"]]
        require += [rf"dish needs {re.escape(r['item']).replace(chr(92) + ' ', ' ')} {r['stage']}{', drained' if r.get('drained') else ''}: met"
                    for r in ab.get("stage") or []]
        if ab.get("combine"):
            require += [rf"dish needs everything combined in the pan \(stirred {ab['combine']['stir_s']:g} s after the drain\): met"]
    success = {"require": require, "forbid": ["burner_\\w+: on", "burnt", "overcooked", "fridge: open"]}
    rec = conv["recipe"]
    lines = "\n".join(f"- {m['line']}" + ("" if m["kind"] else f"  [{m['how']}]") for m in conv["mapping"])
    steps = "\n".join(f"  {s['id']}. {s['text']}" + (f"  [after {', '.join(s['depends_on'])}]" if s["depends_on"] else "")
                      + ({"omitted": "  [left out: skip it]", "adapted": f"  [adapted: {s['note']}]",
                         "note": f"  [not an action: {s['note']}]", "abstract": f"  [{s['note']}]"}.get(s["status"], ""))
                      for s in conv["steps"])
    changes = "\n".join(f"- {a['kind']}: {a['subject']}: {a['change']}" for a in conv["adapted"]["adaptations"])
    prompt = (f"Cook this recipe, {'the whole recipe as written' if serve_in else 'one portion'}, with what this kitchen has."
              f"\n\n{rec['title']}\n\nIngredients\n{lines}\n\n"
              + ("The recipe's own steps, as supplied:\n" + "\n".join(f"  {i}. {t}" for i, t in
                                                                     enumerate(handoff.get("source_steps"), 1)) + "\n\n"
                 if handoff.get("source_steps") else "")
              + f"Its steps, as extracted:\n{steps}\n\nADAPTED variant (reviewed in the recipe agent before this run):\n"
              f"{changes or '- none'}\n\n" + ("Serve it in the pan it was cooked in (no plate)." if serve_in
                                               else "One of each food. Serve it on the plate."))
    pantry = ((profile.get("abstract") or {}).get("pantry") or {}) if ab else {}
    if ab:
        stock = "\n".join(f"- {n}: {float(it['amount']):g} {it['unit']}" + (f" ({it['form']})" if it.get("form") else "")
                          for n, it in pantry.items())
        needs = "\n".join([f"- add {a['amount']:g} {a['unit']} of {a['item']}" + (" to the food while it cooks" if a["cooked"]
                                                                                 else " (no heat needed)") for a in ab["add"]]
                          + [f"- cut the {c['food'].replace('_', ' ')} ({c['style']}) while it is raw" for c in ab["cut"]])
        if ab.get("stage"):
            needs += "\n" + "\n".join(f"- the {r['item']} {r['stage']}" + (", drained into the pan" if r.get("drained") else "")
                                      + " (simulated stage)" for r in ab["stage"])
        if ab.get("combine"):
            needs += f"\n- everything stirred together in the pan for {ab['combine']['stir_s']:g} s after the drain"
        cook = "\n".join(f"- {item}: " + ", ".join(f"{k} after {int(v) // 60}:{int(v) % 60:02d} of heat" for k, v in t.items()
                                                  if k != "in") + (" (only while the water boils)" if t.get("in") else "")
                         for item, t in (ab.get("cook") or {}).items())
        start = "\n".join(f"- the {box} starts with {', '.join(f'{k} ({v.get(chr(102) + chr(111) + chr(114) + chr(109)) or v})' for k, v in its.items())}"
                          for box, its in (ab.get("start") or {}).items())
        prompt += (f"\n\nABSTRACT actions (state only, nothing rendered): cut, add_ingredient"
                   + (", drain" if ab.get("combine") or any(r.get("drained") for r in ab.get("stage") or []) else "")
                   + f".\nPANTRY (finite; add_ingredient takes from it):\n{stock}\n\nThe served dish must show:\n"
                   f"{needs or '- nothing abstract'}")
        if cook:
            prompt += (f"\n\nSIMULATED cook stages (seconds of heat in a container on a lit burner; simulated time, "
                       f"not wall time; not a food-safety measure):\n{cook}")
        if start:
            prompt += f"\n\nAt the start (initial preparation assumptions):\n{start}"
    return {
        "name": conv["job_name"],
        "goal": (f"{rec['title']}, adapted for RoboCasa: the whole recipe, served in the pan; burners off, fridge closed"
                 if serve_in else f"{rec['title']}, adapted for RoboCasa: one portion with {', '.join(served)}, served on "
                 "the plate; burners off, fridge closed"),
        "prompt": prompt,
        "user": ("served in the pan; the adaptations listed were reviewed" if serve_in
                 else "one portion, served on the plate; the adaptations listed were reviewed"),
        "source": {"url": rec["url"], "title": rec["title"], "content_hash": rec["content_hash"],
                   "from": "recipe_agent UI selection", "session": rec["session"], "candidate_id": rec["candidate_id"],
                   "profile": f"{profile['name']}@{profile.get('version')}",
                   "swapped": [a["change"] for a in conv["adapted"]["adaptations"] if a["kind"] in ("stand_in", "tool")],
                   "left_out": [a["subject"] for a in conv["adapted"]["adaptations"] if a["kind"] in ("omitted", "step_omitted")],
                   "adaptations": conv["adapted"]["adaptations"]},
        "limits": {"max_turns": 250, "max_llm_cost_usd": 5.0},
        **({"library": "chefbot_abstract", "mode": "abstract"} if ab else {}),
        "robocasa": {"layout": 2, "style": 2, "success": success,
                     **({"abstract": {"pantry": {n: {k: v for k, v in it.items() if k in ("amount", "unit", "form")}
                                                 for n, it in pantry.items()},
                                      "require": {"add": ab["add"], "cut": ab["cut"],
                                                  **({"stage": ab["stage"]} if ab.get("stage") else {}),
                                                  **({"combine": ab["combine"]} if ab.get("combine") else {})},
                                      **{k: ab[k] for k in ("cook", "start", "serve_in") if ab.get(k)}}} if ab else {}),
                     "objects": [{"category": n, "model": models[n], "surface": "counter",
                                  **({"near": "stove"} if ab and ab.get("start") and n in ("pan", "saucepan") else {})}
                                 for n in names]},
    }


def job_yaml(conv: dict) -> str:
    rec = conv["recipe"]
    return (f"# {rec['title']}: {rec['url']}\n# Made by recipe_planning/recipe_ir/to_robocasa.py from the recipe agent's "
            f"selection {rec['session']}/{rec['candidate_id']} (ADAPTED variant; adaptations in source.adaptations).\n"
            + yaml.safe_dump(conv["job"], sort_keys=False, allow_unicode=True, width=120))
