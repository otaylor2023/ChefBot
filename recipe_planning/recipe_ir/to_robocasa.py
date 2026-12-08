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
    reqs = handoff.get("requirements") or {}
    adaptations: list[dict] = []
    blockers: list[dict] = []
    mapping: list[dict] = []
    kept: dict[str, list[str]] = {}          # kind -> recipe lines it stands for
    omitted_names: list[str] = []

    def adapt(kind, subject, change, why):
        adaptations.append({"kind": kind, "subject": subject, "change": change, "why": why})

    def block(kind, subject, why, change_needed):
        blockers.append({"kind": kind, "subject": subject, "why": why, "change_needed": change_needed})

    # -- ingredients
    for ing in reqs.get("ingredients") or []:
        name, line = ing.get("name") or "", ing.get("source_line") or ing.get("name") or ""
        kind, stand_in = _food_kind(name, foods)
        if kind:
            kept.setdefault(kind, []).append(line)
            how = "stand_in" if stand_in else "exact"
            if stand_in:
                adapt("stand_in", line, f"{name} -> RoboCasa '{kind}'", f"RoboCasa has one generic {kind} model")
            amt, unit = ing.get("amount"), (ing.get("unit") or "count")
            if amt is not None and (unit != "count" or float(amt) > 1):
                adapt("quantity", line, f"{amt:g} {unit if unit != 'count' else ''}".strip() + f" -> one {kind}",
                      "RoboCasa spawns one of each food, whatever the recipe asks for")
            mapping.append({"line": line, "kind": kind, "how": how})
            continue
        if ing.get("optional"):
            adapt("omitted", line, "left out (optional in the recipe)", "not in the RoboCasa kitchen")
            how = "omitted"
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
    if not kept:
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
        "job": None, "job_name": None,
    }
    if adapted_ok:
        out["job_name"] = "ui_" + _slug(rec.get("title") or handoff.get("candidate_id") or "recipe")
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
    # crack goes straight into a pan, pot, saucepan or bowl (fixture_actuator.crack_egg); beating needs a bowl
    needs_bowl = "bowl" in conv["equipment"] or any("beat" in s["operations"] for s in conv["steps"] if s["status"] != "omitted")
    obj = lambda k: k.replace(" ", "_")  # noqa: E731
    names = [obj(f) for f in served] + cookware + utensils + (["bowl"] if needs_bowl else []) + ["plate"]
    names = list(dict.fromkeys(names))
    missing = [n for n in names if n not in models]
    if missing:
        raise ValueError(f"no RoboCasa model for {missing} (profile models: {sorted(models)})")
    pat = lambda f: r"(cracked_)?egg(_\d+)?" if f == "egg" else obj(f)  # noqa: E731
    require = [f"{pat(f)}: on plate" for f in served]
    if heated:
        require += [f"{pat(f)}: cook state = {_done_stage(f, profile)}" for f in served if _done_stage(f, profile)]
    success = {"require": require, "forbid": ["burner_\\w+: on", "burnt", "overcooked", "fridge: open"]}
    rec = conv["recipe"]
    lines = "\n".join(f"- {m['line']}" + ("" if m["kind"] else f"  [{m['how']}]") for m in conv["mapping"])
    steps = "\n".join(f"  {s['id']}. {s['text']}" + (f"  [after {', '.join(s['depends_on'])}]" if s["depends_on"] else "")
                      + ({"omitted": "  [left out: skip it]", "adapted": f"  [adapted: {s['note']}]"}.get(s["status"], ""))
                      for s in conv["steps"])
    changes = "\n".join(f"- {a['kind']}: {a['subject']}: {a['change']}" for a in conv["adapted"]["adaptations"])
    prompt = (f"Cook this recipe, one portion, with what this kitchen has.\n\n{rec['title']}\n\nIngredients\n{lines}\n\n"
              f"Its steps, as extracted:\n{steps}\n\nADAPTED variant (reviewed in the recipe agent before this run):\n"
              f"{changes or '- none'}\n\nOne of each food. Serve it on the plate.")
    return {
        "name": conv["job_name"],
        "goal": f"{rec['title']}, adapted for RoboCasa: one portion with {', '.join(served)}, served on the plate; "
                "burners off, fridge closed",
        "prompt": prompt,
        "user": "one portion, served on the plate; the adaptations listed were reviewed",
        "source": {"url": rec["url"], "title": rec["title"], "content_hash": rec["content_hash"],
                   "from": "recipe_agent UI selection", "session": rec["session"], "candidate_id": rec["candidate_id"],
                   "profile": f"{profile['name']}@{profile.get('version')}",
                   "swapped": [a["change"] for a in conv["adapted"]["adaptations"] if a["kind"] in ("stand_in", "tool")],
                   "left_out": [a["subject"] for a in conv["adapted"]["adaptations"] if a["kind"] in ("omitted", "step_omitted")],
                   "adaptations": conv["adapted"]["adaptations"]},
        "limits": {"max_turns": 250, "max_llm_cost_usd": 5.0},
        "robocasa": {"layout": 2, "style": 2, "success": success,
                     "objects": [{"category": n, "model": models[n], "surface": "counter"} for n in names]},
    }


def job_yaml(conv: dict) -> str:
    rec = conv["recipe"]
    return (f"# {rec['title']}: {rec['url']}\n# Made by recipe_planning/recipe_ir/to_robocasa.py from the recipe agent's "
            f"selection {rec['session']}/{rec['candidate_id']} (ADAPTED variant; adaptations in source.adaptations).\n"
            + yaml.safe_dump(conv["job"], sort_keys=False, allow_unicode=True, width=120))
