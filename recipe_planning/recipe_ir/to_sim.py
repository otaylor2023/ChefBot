"""actions.json + a simulator scene -> an EXECUTABLE ChefBot symbolic-sim job, or the specific blockers.

to_job.py compiles a recipe into ChefBot's step format (goal / done_when / depends_on / hint) but no scene and no
success rules, so nothing it makes can run in the simulator. This module is the binding for the symbolic sim:

  * the sim's hard constraints come from skills/chefbot_sim_constraints.yaml, GENERATED from the simulator's code
    (sim_integration/dump_constraints.py); nothing here hand-copies what the sim accepts;
  * every recipe ingredient must bind to a sim object kind present in the scene in sufficient COUNT (the sim has no
    amounts: one teaspoon of milk is the sim's one milk item, which is stated as an assumption);
  * every recipe container / tool must bind to a sim object in the scene;
  * every main-path step must bind to a sequence of sim tools (go_to, align, pick_up, place, lower_into, squeeze,
    release, lift_out, stir, pour, turn_on, turn_off, wait, open, close);
  * unsupported operations, unknown ingredients, preparation states, missing objects and short counts BLOCK: there is
    no "drop the step and carry on". The only way past a blocker is an explicit, named ADAPTATION (omit an ingredient
    or step, with a reason), and the output says "adapted variant", lists every change, and keeps the published
    recipe's own verdict separately.

Output (bind()): {"executable": bool, "variant": "published" | "adapted", "adaptations": [...], "blockers": [...],
"assumptions": [...], "ingredients": [...], "equipment": [...], "steps": [step trace -> ops], "job": {...} | None,
"script": [ops] | None}. The job is ChefBot's task format (chefbot/jobs/*.yaml) WITH a `symbolic:` block (objects
and ground-truth success); `script` is a list of abstract ops that sim_integration/run_sim.py expands into tool
calls. Deterministic, no LLM, no ChefBot import (the recipe side stays robot-independent).
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Any
import yaml

CONSTRAINTS_PATH = Path(__file__).resolve().parents[1] / "skills" / "chefbot_sim_constraints.yaml"

# Words that may sit in front of a food's name without changing what it is ("large eggs" is egg; "peanut butter" is
# NOT butter: an unknown modifier means no binding, and the step blocks).
NEUTRAL = {"large", "extra-large", "extra", "medium", "small", "fresh", "whole", "raw", "cold", "chilled", "room",
           "temperature", "free-range", "organic", "unsalted", "salted", "cow's", "dairy", "white", "brown", "of",
           "your", "choice", "good", "quality", "pasture-raised", "yellow", "red", "russet", "yukon", "gold", "baby"}
# NOT neutral on purpose: green (green onion is a scallion), sweet (sweet potato), peanut, plant, cream (cream cheese)
# Recipe container words -> the sim's object kind. The sim has one kind of each; the specific type is an assumption.
CONTAINER_WORDS = [("frying pan", "pan"), ("saute pan", "pan"), ("sauté pan", "pan"), ("skillet", "pan"), ("wok", "pan"),
                   ("saucepan", "pot"), ("stockpot", "pot"), ("pot", "pot"), ("pan", "pan"), ("ramekin", "bowl"),
                   ("dish", "bowl"), ("bowl", "bowl"), ("plate", "plate"), ("mug", "mug")]
TOOL_WORDS = {"whisk": "whisk", "spatula": "spatula", "rubber spatula": "spatula", "wooden spoon": "wooden spoon",
              "spoon": "spoon"}
# Verbs with a binding rule below. Everything else blocks (even when the skills profile calls it "supported").
BOUND_VERBS = {"crack", "transfer", "mix", "heat", "cook", "turn_off", "wait"}
COOK_TARGET = {"cracked egg": "set", "egg": "set"}       # what "cooked" means for a kind, as the sim names its stages
STIR_WORDS = re.compile(r"\b(stir|stirring|fold|folding|scrambl\w*|pull\w* (a |the )?(rubber )?spatula|push\w*)\b", re.I)


def load_constraints(path: Path = CONSTRAINTS_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _singular(w: str) -> str:
    w = w.lower()
    if w.endswith("oes"):
        return w[:-2]
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _alternatives(name: str) -> list[str]:
    parts = re.split(r",\s*(?:or\s+)?|\s+or\s+", name.lower())
    return [p.strip() for p in parts if p.strip()]


def kind_of_food(alt: str, kinds: list[str]) -> str | None:
    """The sim kind an ingredient alternative IS: the kind's words must end the name and every other word must be
    a neutral modifier. 'large eggs' -> egg; 'milk' -> milk; 'plant milk' -> None; 'olive oil' -> None."""
    words = [_singular(w) for w in re.findall(r"[a-z'\-]+", alt.lower())]
    for k in sorted(kinds, key=lambda k: -len(k.split())):
        kw = k.split()
        if words[-len(kw):] == kw and all(w in NEUTRAL for w in words[:-len(kw)]):
            return k
    return None


def kind_of_container(t: str) -> str | None:
    t = (t or "").lower()
    for alt in _alternatives(t):
        for word, kind in CONTAINER_WORDS:
            if re.search(r"\b" + re.escape(word) + r"s?\b", alt):
                return kind
    return None


def _count(quantity: str | None) -> tuple[int | None, str | None]:
    """(count, unit) from an IR quantity string: '3' -> (3, None); '1 teaspoon' -> (None, 'teaspoon')."""
    if not quantity:
        return None, None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(.*)$", quantity)
    if not m:
        return None, quantity
    n, unit = float(m.group(1)), m.group(2).strip() or None
    if unit is None or _singular(unit) in ("count", "large", "whole", "egg", "piece"):
        return int(round(n)), None
    return None, unit


class Binder:
    def __init__(self, actions: dict, scene: dict, adaptation: dict | None = None, constraints: dict | None = None):
        self.C = constraints or load_constraints()
        self.ins = actions["instructions"]
        self.feas = {p["id"]: p for p in (actions.get("feasibility") or {}).get("per_step", [])}
        # YAML 1.1 reads an unquoted `on:` key as True (the sim's loader converts it back the same way)
        scene = {**scene, "objects": [{("on" if k is True else k): v for k, v in o.items()} for o in scene["objects"]]}
        self.scene = scene
        self.adapt = adaptation or {}
        self.omit_ing = {x["id"]: x["reason"] for x in self.adapt.get("omit_ingredients", [])}
        self.omit_step = {x["id"]: x["reason"] for x in self.adapt.get("omit_steps", [])}
        self.add_steps = list(self.adapt.get("add_steps", []))
        self.blockers: list[dict] = []
        self.assumptions: list[str] = []
        self.objects = {o["name"]: o for o in scene["objects"]}

    # -- helpers -----------------------------------------------------------------------------------------------
    def block(self, kind: str, subject: str, why: str, fix: str | None = None):
        self.blockers.append({"kind": kind, "subject": subject, "why": why, **({"change_needed": fix} if fix else {})})

    def scene_kind(self, name: str) -> str:
        o = self.objects[name]
        return o.get("kind") or re.sub(r"_\d+$", "", name).replace("_", " ")

    def of_kind(self, kind: str) -> list[str]:
        return [n for n in self.objects if self.scene_kind(n) == kind]

    # -- binding -----------------------------------------------------------------------------------------------
    def bind(self) -> dict[str, Any]:
        steps = self.ins.get("steps") or []
        if self.ins.get("status") not in ("valid", None) or not steps:
            self.block("extraction", "recipe", f"Recipe IR status {self.ins.get('status')}: nothing to bind")
            return self._out([], [], [], None, None)
        self._check_scene()
        ings = self._bind_ingredients(steps)
        conts = self._bind_containers(steps)
        tools = self._bind_tools(steps)
        trace, script = self._bind_steps(steps, ings, conts, tools)
        executable = not self.blockers
        job = self._job(trace, ings, conts) if executable else None
        return self._out(ings, conts + tools, trace, job, script if executable else None)

    def _out(self, ings, eq, trace, job, script):
        changes = ([{"omit_ingredient": k, "reason": v} for k, v in self.omit_ing.items()]
                   + [{"omit_step": k, "reason": v} for k, v in self.omit_step.items()]
                   + [{"add_step": s["id"], "goal": s["goal"], "reason": s["reason"]} for s in self.add_steps])
        return {"executable": not self.blockers, "variant": "adapted" if changes else "published",
                "adaptations": changes, "blockers": self.blockers, "assumptions": list(dict.fromkeys(self.assumptions)),
                "ingredients": ings, "equipment": eq, "steps": trace, "job": job, "script": script,
                "constraints_source": self.C.get("source")}

    def _check_scene(self):
        """Objects must sit on a known place, and a fixture holds only as many objects as it has slots."""
        fx = self.C["default_kitchen_fixtures"]
        burners = {f"burner_{i + 1}" for i in range(sum(len(v.get("burners") or []) for v in fx.values()))}
        per: dict[str, int] = {}
        for o in self.scene["objects"]:
            place = o.get("on") or o.get("in")
            if place not in fx and place not in burners and place not in self.objects:
                self.block("scene", o["name"], f"unknown place {place!r}")
            if place in fx:
                per[place] = per.get(place, 0) + 1
        slot = self.C["slot_m"]
        for place, n in per.items():
            half = max(0.0, fx[place].get("width", 0.6) / 2 - slot / 2)
            cap = int(half * 2 / slot + 1e-9) + 1 if half > 0 else 1
            if fx[place].get("kind") == "trash can":
                continue
            if n > cap:
                self.block("scene", place, f"{n} objects on/in the {place}, which has {cap} slots: the simulator would "
                           "give the extra one no position (it is never seen)", f"move {n - cap} object(s) elsewhere")

    def _used_ingredients(self, steps) -> set[str]:
        used = set()
        for s in steps:
            if s["on_main_path"] and s["id"] not in self.omit_step:
                for a in s["acts_on"]:
                    used.update(a.get("made_of") or [a["ref"]])
        return used

    def _bind_ingredients(self, steps) -> list[dict]:
        used, out = self._used_ingredients(steps), []
        for i in self.ins["inventory"]["ingredients"]:
            row = {"id": i["id"], "recipe": i["name"], "quantity": i.get("quantity")}
            if i["id"] in self.omit_ing:
                out.append({**row, "binding": "omitted (adaptation)", "reason": self.omit_ing[i["id"]]})
                continue
            if i["id"] not in used:
                out.append({**row, "binding": "not used by a kept step" + (" (optional)" if i.get("optional") else "")})
                if not i.get("optional"):
                    self.block("ingredient", i["name"],
                               "required ingredient that no kept step uses: it would be silently dropped",
                               "omit it explicitly (adaptation) or keep the step that uses it")
                continue
            alts = _alternatives(i["name"])
            kinds = [(a, kind_of_food(a, self.C["food_kinds"])) for a in alts]
            present = [(a, k) for a, k in kinds if k and self.of_kind(k)]
            if not any(k for _, k in kinds):
                out.append({**row, "binding": "none"})
                self.block("ingredient", i["name"], "not a simulator object kind (the sim's foods: "
                           + ", ".join(self.C["food_kinds"]) + ")", "omit it (adaptation) or add the kind to the simulator")
                continue
            if not present:
                k = next(k for _, k in kinds if k)
                out.append({**row, "binding": k, "in_scene": 0})
                self.block("missing_ingredient", i["name"], f"the scene has no {k}", f"put a {k} in the scene")
                continue
            alt, kind = present[0]
            n, unit = _count(i.get("quantity"))
            need = n if n is not None else 1
            have = self.of_kind(kind)
            row.update(binding=kind, chose=alt if len(alts) > 1 else None, need=need, in_scene=len(have), objects=have[:need])
            if n is None:
                self.assumptions.append(f"{i['name']} ({i.get('quantity') or 'no amount'}) is the sim's single {kind} item: "
                                        "the simulator has no amounts")
            if len(alts) > 1:
                self.assumptions.append(f"'{i['name']}': using the {alt} alternative ({kind})")
            if len(have) < need:
                self.block("insufficient_quantity", i["name"], f"needs {need} {kind}, the scene has {len(have)}",
                           f"put {need - len(have)} more {kind} in the scene")
            out.append(row)
        return out

    def _bind_containers(self, steps) -> list[dict]:
        out, seen = [], {}
        for c in self.ins["inventory"].get("containers", []):
            kept = [s for s in steps if s["on_main_path"] and s["id"] not in self.omit_step and
                    ((s.get("goes_to") or {}).get("ref") == c["id"] or any(e.get("ref") == c["id"] for e in s["equipment"]))]
            if not kept:
                continue
            kind = kind_of_container(c["type"])
            row = {"recipe": c["type"], "id": c["id"], "role": "container", "binding": kind}
            if kind is None:
                self.block("equipment", c["type"], "no simulator object kind for this container")
            elif kind not in self.C["containers"] and kind not in ("plate",):
                self.block("equipment", c["type"], f"the sim's {kind} is not a container")
            else:
                holds = {o.get("in") or o.get("on") for o in self.scene["objects"]}
                free = ([n for n in self.of_kind(kind) if n not in seen.values() and n not in holds]   # empty first
                        or [n for n in self.of_kind(kind) if n not in seen.values()])
                if not free:
                    self.block("missing_equipment", c["type"], f"the scene has no (free) {kind}", f"put a {kind} in the scene")
                else:
                    seen[c["id"]] = row["object"] = free[0]
                    if kind_of_container(c["type"]) and c["type"].lower() not in (kind, kind + "s"):
                        self.assumptions.append(f"'{c['type']}' is the sim's {kind} (the sim has one kind of {kind})")
            out.append(row)
        self.container_obj = seen
        return out

    def _bind_tools(self, steps) -> list[dict]:
        out = []
        kept = {s["id"] for s in steps if s["on_main_path"] and s["id"] not in self.omit_step}
        self.tool_obj = {}
        for t in self.ins["inventory"].get("tools", []):
            if t.get("optional_only") or not (set(t["steps"]) & kept):
                continue
            kind = TOOL_WORDS.get(t["tool"])
            row = {"recipe": t["tool"], "role": "tool", "steps": sorted(set(t["steps"]) & kept), "binding": kind}
            if kind is None:
                self.block("equipment", t["tool"], "no simulator tool for it (the sim's hand tools: "
                           + ", ".join(self.C["utensils"] + list(self.C["trigger_tools"])) + ")")
            elif not self.of_kind(kind):
                self.block("missing_equipment", t["tool"], f"the scene has no {kind}", f"put a {kind} in the scene")
            else:
                self.tool_obj[t["tool"]] = row["object"] = self.of_kind(kind)[0]
                if kind == "whisk":
                    self.assumptions.append("the recipe's whisk is the sim's ELECTRIC whisk (squeeze to run); "
                                            "the sim has no hand whisk")
            out.append(row)
        return out

    # -- steps -------------------------------------------------------------------------------------------------
    def _bind_steps(self, steps, ings, conts, tools):
        ing_obj = {r["id"]: r.get("objects", []) for r in ings}
        ing_kind = {r["id"]: r.get("binding") for r in ings}
        holder: dict[str, str] = {}          # IR material ref -> scene container object it is in
        kinds_in: dict[str, list[str]] = {}  # container object -> sim kinds of the food in it
        trace, script = [], []
        self.pan_lit = False
        self.pending_heat: dict[str, str] = {}   # pan object -> heat step id (placed on a burner, not yet lit)
        self.heat_started: dict[str, bool] = {}
        self.success: list[str] = []
        self.done_truth: dict[str, list[str]] = {}
        main = [s for s in steps if s["on_main_path"]]
        for s in [s for s in steps if not s["on_main_path"]]:
            trace.append({"id": s["id"], "verb": s["verb"], "recipe": s["instruction"], "binding": "not on the main path "
                          "(optional / garnish): not compiled", "ops": []})
        for s in main:
            row = {"id": s["id"], "verb": s["verb"], "recipe": s["instruction"], "after": s["after"],
                   "profile_status": self.feas.get(s["id"], {}).get("status")}
            if s["id"] in self.omit_step:
                trace.append({**row, "binding": "omitted (adaptation)", "reason": self.omit_step[s["id"]], "ops": []})
                continue
            if s["verb"] not in BOUND_VERBS:
                self.block("unsupported_operation", f"{s['id']} {s['verb']}",
                           f"'{s['instruction'][:70]}': no simulator skill for '{s['verb']}'"
                           + (f" ({self.feas[s['id']].get('note')})" if self.feas.get(s['id'], {}).get('note') else ""),
                           "omit the step explicitly (adapted variant) or add a sim skill")
                trace.append({**row, "binding": "BLOCKED", "ops": []})
                continue
            ops, done, truth, why = self._step_ops(s, ing_obj, ing_kind, holder, kinds_in)
            if why:
                self.block("unsupported_operation", f"{s['id']} {s['verb']}", why)
                trace.append({**row, "binding": "BLOCKED", "ops": []})
                continue
            self.done_truth[s["id"]] = truth
            trace.append({**row, "binding": "bound", "sim_done_when": done, "truth": truth, "ops": ops})
            script.append(("step", s["id"]))
            script += ops
        for a in self.add_steps:
            ops, done, truth, why = self._added(a, holder)
            if why:
                self.block("adaptation", a["id"], why)
                continue
            self.done_truth[a["id"]] = truth
            trace.append({"id": a["id"], "verb": a["verb"], "recipe": None, "goal": a["goal"], "binding": "added (adaptation)",
                          "reason": a["reason"], "sim_done_when": done, "truth": truth, "ops": ops})
            script.append(("step", a["id"]))
            script += ops
        for pan, sid in self.pending_heat.items():
            self.block("ordering", sid, f"the {pan} is put on a burner but no food ever goes in: the sim turns an empty "
                       f"lit burner off after {self.C['safety']['empty_burner_s']:.0f} s")
        self.kinds_in = kinds_in
        return trace, script

    def _container_of(self, s) -> str | None:
        ref = (s.get("goes_to") or {}).get("ref") or (s["equipment"][0].get("ref") if s["equipment"] else None)
        return self.container_obj.get(ref)

    def _step_ops(self, s, ing_obj, ing_kind, holder, kinds_in):
        v, dest = s["verb"], self._container_of(s)
        out_ref = (s.get("result") or {}).get("id")
        if v == "crack":
            refs = [a["ref"] for a in s["acts_on"]]
            eggs = [o for r in refs for o in ing_obj.get(r, [])]
            if any(ing_kind.get(r) != "egg" for r in refs):
                return [], None, [], "the sim cracks eggs only"
            cracker = (self.of_kind("egg cracker") or [None])[0]
            if cracker is None:
                self.block("missing_equipment", "egg cracker", "cracking in the sim needs the egg-cracker gadget; the scene has none",
                           "put an egg_cracker in the scene")
                return [], None, [], None
            if "trash_can" not in self.C["default_kitchen_fixtures"]:
                return [], None, [], "no trash can for the shells"
            if dest is None or self.scene_kind(dest) not in self.C["lower_targets"]:
                return [], None, [], f"the egg cracker can only crack over a {', '.join(self.C['lower_targets'])}"
            ops = [("crack", e, cracker, dest) for e in eggs]
            n0 = sum(k == "cracked egg" for k in kinds_in.get(dest, []))
            kinds_in.setdefault(dest, []).extend(["cracked egg"] * len(eggs))
            holder[out_ref] = dest
            names = [f"cracked_egg_{n0 + i + 1}" for i in range(len(eggs))]
            self.cracked = getattr(self, "cracked", []) + names
            truth = [f"{n}: inside {dest}" for n in names]
            self.shells = getattr(self, "shells", 0) + len(eggs)
            return ops, f"{len(eggs)} cracked egg(s) inside the {dest}, no eggshell in it", truth, None
        if v == "transfer":
            if dest is None:
                return [], None, [], "no destination container bound"
            ops, truth = [], []
            for a in s["acts_on"]:
                if a["kind"] == "ingredient" or a["ref"] in ing_obj:
                    for o in ing_obj.get(a["ref"], []):
                        ops += self._light_if_pending(dest)
                        ops.append(("put", o, dest))
                        kinds_in.setdefault(dest, []).append(ing_kind[a["ref"]])
                        truth.append(f"{o}: inside {dest}")
                else:
                    src = holder.get(a["ref"])
                    if src is None:
                        return [], None, [], f"don't know where '{a['ref']}' is"
                    if src == dest:
                        continue
                    ops += self._light_if_pending(dest)
                    ops.append(("pour", src, dest))
                    kinds_in.setdefault(dest, []).extend(kinds_in.pop(src, []))
                    for r, c in list(holder.items()):
                        if c == src:
                            holder[r] = dest
                    truth += [f"{n}: inside {dest}" for n in getattr(self, "cracked", [])]
            if out_ref:
                holder[out_ref] = dest
            return ops, f"it is all inside the {dest}", truth, None
        if v == "mix":
            src = holder.get(s["acts_on"][0]["ref"]) if s["acts_on"] else dest
            dest = src or dest
            if dest is None:
                return [], None, [], "no container to mix in"
            wants_whisk = "whisk" in s["instruction"].lower()
            tool = self.tool_obj.get("whisk") if wants_whisk else None
            tool = tool or self.tool_obj.get("spoon") or self.tool_obj.get("spatula")
            if tool is None:
                return [], None, [], "nothing in the scene to mix with"
            beat = "cracked egg" in kinds_in.get(dest, [])
            w = self.C["whisk"]
            if self.scene_kind(tool) == "whisk":
                secs = w["beaten_after"] + 10
                ops = [("whisk", tool, dest, secs)]
            else:
                secs = (w["beaten_after"] / w["spoon_rate"] + 10) if beat else 20
                ops = [("stir_in", tool, dest, secs)]
            if out_ref:
                holder[out_ref] = dest
            truth = [f"{n}: beaten" for n in getattr(self, "cracked", [])] if beat else []
            if beat:
                self.success += truth
            return ops, "mixed" + (" (the cracked eggs beaten)" if beat else ""), truth, None
        if v == "heat":
            pan = dest
            if pan is None or self.scene_kind(pan) not in self.C["cookware"]:
                return [], None, [], "heat needs a pan or pot on a burner"
            if kinds_in.get(pan):                 # food is already in it: light the burner now
                self.heat_steps = getattr(self, "heat_steps", {}) | {s["id"]: pan}
                return [("on_burner_lit", pan)], f"the {pan} is on a burner that is on", [f"{pan}: on burner_"], None
            self.pending_heat[pan] = s["id"]
            lvl = s["settings"].get("heat")
            if lvl:
                self.assumptions.append(f"{s['id']}: '{lvl}' heat is not represented: the sim's burners are on or off "
                                        "(its cooking times are for a medium burner)")
            self.assumptions.append("preheating is not modelled: an empty pan does not heat; food heats while it is "
                                    "in cookware on a lit burner. The burner is lit right before the food goes in "
                                    f"(an empty lit burner turns itself off after {self.C['safety']['empty_burner_s']:.0f} s)")
            self.heat_steps = getattr(self, "heat_steps", {}) | {s["id"]: pan}
            later_stir = any(x["verb"] == "cook" and x["id"] not in self.omit_step and x["on_main_path"] and
                             STIR_WORDS.search(re.sub(r"without (stirring|folding)", "", x["instruction"], flags=re.I))
                             for x in self.ins["steps"])
            stage = self.tool_for_stir() if later_stir else None
            if stage:
                self.assumptions.append(f"one gripper: the {stage} is staged on the stove next to the pan before the "
                                        "burner is lit, and the emptied container is set down there, so stirring starts "
                                        "soon after the food goes in")
            return [("on_burner", pan, stage)], f"the {pan} is on a burner (lit right before the food goes in)", \
                [f"{pan}: on burner_"], None
        if v == "cook":
            src = holder.get(s["acts_on"][0]["ref"]) if s["acts_on"] else dest
            pan = src or dest
            if pan is None or self.scene_kind(pan) not in self.C["cookware"]:
                return [], None, [], "cook: the food is not in a pan or pot"
            if pan in self.pending_heat:
                return [], None, [], f"cook: the {pan} was never lit"
            foods = kinds_in.get(pan, [])
            targets = {COOK_TARGET.get(k) for k in foods if k in COOK_TARGET}
            if not foods or not targets:
                return [], None, [], f"cook: no sim doneness target for {sorted(set(foods)) or 'an empty pan'}"
            target_kind = "cracked egg" if "cracked egg" in foods else next(k for k in foods if k in COOK_TARGET)
            stages = self.C["cooking_stages_s"][target_kind]
            if "water" in foods and target_kind == "egg":
                return [], None, [], ("the sim has no boiling model: an egg in a pot of water heats on the same clock as "
                                      "an egg fried in a pan (set at %ss, overcooked at %ss); water changes nothing"
                                      % (stages["set"], stages["overcooked"]))
            stir = bool(STIR_WORDS.search(re.sub(r"without (stirring|folding)", "", s["instruction"], flags=re.I)))
            dur = s["settings"].get("duration_s")
            last = not any(x for x in self.ins["steps"] if x["on_main_path"] and x["id"] not in self.omit_step
                           and x["verb"] == "cook" and s["id"] in x["after"])
            raw = (s["done_when"].get("raw") or "")
            if last:
                # the doneness cue -> a heat total inside the sim's target stage window
                lo, hi = stages["set"], stages.get("overcooked", stages.get("burnt"))
                aim = lo + 30 if re.search(r"mostly set|soft|liquid", raw, re.I) else (lo + hi) / 2
                if dur:
                    aim = dur
                    if not lo <= aim < hi:
                        return [], None, [], (f"the recipe's {aim:.0f} s of cooking is outside the sim's 'set' window "
                                              f"({lo}-{hi} s)")
                rng = re.findall(r"(\d+)\s*(?:to|-)\s*(\d+)\s*minutes?", raw)
                if rng:
                    aim = (int(rng[0][0]) + int(rng[0][1])) / 2 * 60
                    if not lo <= aim < hi:
                        return [], None, [], (f"the recipe's {rng[0][0]}-{rng[0][1]} min gives {aim:.0f} s of heat, outside "
                                              f"the sim's '{'set'}' window ({lo}-{hi} s)")
                op = ("stir_until_heat" if stir else "wait_until_heat", self.tool_for_stir() if stir else None, pan, aim,
                      self.C["whisk"]["scrambled_after"] + 15 if stir else 0, hi)
                if stir and op[1] is None:
                    return [], None, [], "stirring needs a spatula or spoon in the scene"
                truth = [f"{n}: cook state = set" for n in getattr(self, "cracked", [])]
                if stir:
                    truth += [f"{n}: scrambled" for n in getattr(self, "cracked", [])]
                else:
                    truth += [f"{n}: set in one piece, not scrambled" for n in getattr(self, "cracked", [])]
                self.success += truth
                return [op], f"cooked to the sim's 'set' stage ({aim:.0f} s of heat in all)" + (", scrambled" if stir else ""), truth, None
            secs = dur or (10 if re.search(r"few seconds", raw + s["instruction"], re.I) else 20)
            tool = self.tool_for_stir() if stir else None
            if stir and tool is None:
                return [], None, [], "stirring needs a spatula or spoon in the scene"
            return [("stir_in", tool, pan, secs) if stir else ("wait", secs)], \
                f"{'stirred' if stir else 'left to cook'} about {secs:.0f} s", [], None
        if v == "turn_off":
            pan = dest
            if pan is None:
                return [], None, [], "turn_off: which burner?"
            return [("burner_off", pan)], "every burner is off", ["__no_lit_burner__"], None
        if v == "wait":
            secs = s["settings"].get("duration_s") or 30
            return [("wait", secs)], f"waited {secs:.0f} s", [], None
        return [], None, [], f"no binding rule for {v}"

    def tool_for_stir(self):
        return self.tool_obj.get("spatula") or self.tool_obj.get("rubber spatula") or self.tool_obj.get("spoon") \
            or self.tool_obj.get("wooden spoon") or next((self.of_kind(k)[0] for k in ("spatula", "spoon", "wooden spoon")
                                                          if self.of_kind(k)), None)

    def _light_if_pending(self, dest):
        if dest in self.pending_heat:
            sid = self.pending_heat.pop(dest)
            return [("burner_on", dest), ("complete", sid)]
        return []

    def _added(self, a, holder):
        if a["verb"] == "turn_off":
            pans = list(getattr(self, "heat_steps", {}).values())
            if not pans:
                return [], None, [], "nothing was heated"
            return [("burner_off", pans[0])], "every burner is off", ["__no_lit_burner__"], None
        return [], None, [], f"no rule to add a '{a['verb']}' step"

    # -- job ---------------------------------------------------------------------------------------------------
    def _job(self, trace, ings, conts) -> dict:
        kept = [t for t in trace if t["binding"] in ("bound", "added (adaptation)")]
        ids = {t["id"] for t in kept}
        after = {s["id"]: s["after"] for s in self.ins["steps"]}

        def deps(sid, seen=None):
            out, seen = [], seen or set()
            for d in after.get(sid, []):
                if d in seen:
                    continue
                seen.add(d)
                out += [d] if d in ids else deps(d, seen)
            return sorted(set(out))
        steps = []
        prev = None
        for t in kept:
            st = {"id": t["id"], "goal": (t["recipe"] or t.get("goal") or t["id"]), "done_when": t["sim_done_when"]}
            if self.adapt:
                omitted = [r["recipe"] for r in ings if r.get("binding") == "omitted (adaptation)"]
                st["hint"] = ("ADAPTED variant" + (f": omitted {', '.join(omitted)}" if omitted else "")
                              + ("; this step is not in the published recipe: " + t["reason"] if not t["recipe"] else "")
                              + " (the recipe's words are kept as the goal; see source.adaptations)")
            d = deps(t["id"]) if t["recipe"] else ([prev] if prev else [])
            if d:
                st["depends_on"] = d
            steps.append(st)
            prev = t["id"]
        names = getattr(self, "cracked", [])
        final_place = None
        for t in reversed(kept):
            for op in t["ops"]:
                if op[0] == "pour":
                    final_place = final_place or op[2]
        require = list(dict.fromkeys(
            ([f"{n}: inside {final_place}" for n in names] if final_place else [])
            + [r for r in self.success if r]
            + [f"{o}: inside {final_place}" for r in ings for o in r.get("objects", [])
               if final_place and r.get("binding") not in ("egg", None)]))
        forbid = ["overcooked", "burnt", "splattered", "has eggshell in it", "fridge: open"]
        if any(t["id"] for t in kept if any(op[0] == "burner_off" for op in t["ops"])):
            forbid.append(r"burner_\w+: on")
        title = self.ins.get("title") or "recipe"
        return {
            "name": re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ("_adapted" if self.adapt else ""),
            "goal": title + (" (ADAPTED for the simulator: see source.adaptations)" if self.adapt else ""),
            "limits": {"max_turns": 400},
            "steps": steps,
            "symbolic": {"kitchen": self.scene.get("kitchen", "default"),
                         **({"start": self.scene["start"]} if self.scene.get("start") else {}),
                         "objects": self.scene["objects"],
                         "success": {"require": require, "forbid": forbid}},
            "source": {"compiled_from": "recipe_planning actions.json via recipe_ir/to_sim.py",
                       "variant": "adapted" if self.adapt else "published",
                       "adaptations": self.adapt, "constraints": self.C.get("source")},
        }


def bind(actions: dict, scene: dict, adaptation: dict | None = None, constraints: dict | None = None) -> dict:
    return Binder(actions, scene, adaptation, constraints).bind()


def truth_rules(report: dict) -> dict:
    """{done_when text: [regex, ...]} for the scripted run's TruthChecker (ground truth judges each step)."""
    out = {}
    for t in report["steps"]:
        if t.get("sim_done_when"):
            out[t["sim_done_when"]] = t.get("truth", [])
    return out
