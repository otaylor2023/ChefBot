"""A recipe found on the web (recipe_planning/find_recipe.py's run folder) -> a ChefBot job for this kitchen.

    python -m chefbot.scripts.web_job recipe_planning/runs/find/<run>            # -> chefbot/jobs/web_<dish>.yaml
    python -m chefbot.scripts.run_agent --task chefbot/jobs/web_<dish>.yaml --plan-from prompt --narrate

The web recipe names things this kitchen doesn't have (tomato passata, garlic, Parmigiano) and quantities a one-arm
robot won't cook (4 eggs). One LLM call maps each ingredient and tool to a kind the kitchen has, or leaves it out;
code checks every answer against the kitchen's kinds. The job then has:

- symbolic.objects: one of each mapped food (perishables in the fridge), the cookware, a plate;
- prompt: the English recipe, Jack's extracted steps (find_recipe --steps), and what was swapped or left out. It has
  no steps: our planner plans it, and its done_when must be grounded (agent/plan/conditions.py);
- success: each cooked food at its done stage and on the plate; nothing burnt or overcooked; burners off; fridge shut.

Writes <run>/kitchen_map.json (the mapping call: request, reply, cost, what code refused) beside the job.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import yaml

from chefbot import library
from chefbot.agent.world.map import label_of
from chefbot.environments.symbolic.world import COOKWARE, CRACKER, FOOD, SPOILED, UTENSILS, WHISK, Timing

REPO = Path(__file__).resolve().parents[2]
_JOBS = library.load().kitchen("symbolic")  # the jobs: section of the library's kitchen_symbolic.yaml
SERVE = _JOBS.group("serve")
LIQUIDS = _JOBS.group("liquids")  # the symbolic kitchen holds these only in a mug: a loose one can't be seen or poured
NEVER_SERVED = _JOBS.group("never_served")  # melted or mixed in, never a part of the plate the success check can look for
GADGETS = {CRACKER, WHISK}  # handheld: the egg cracker cracks an egg over a bowl; the whisk beats what it is lowered into
KINDS = sorted(FOOD - {"cracked egg"} - LIQUIDS) + sorted(COOKWARE) + sorted(UTENSILS) + sorted(GADGETS) + sorted(SERVE)
# models the RoboCasa jobs already use; a job gets a robocasa section only when every object has one
ROBOCASA_MODELS = library.load().kitchen("robocasa").models
# What RoboCasa does without: the egg cracker when its robot cracks the egg it holds (the chefbot library's crack skill,
# environments/robocasa/crack.py).
_RC_CRACK = (library.load().skills("robocasa").get("verbs", {}).get("crack") or {}).get("primitives") or []
ROBOCASA_WITHOUT = {"egg_cracker"} if "crack" in _RC_CRACK else set()
COLD = _JOBS.group("cold")  # start in the fridge
MODEL = "anthropic/claude-sonnet-5.5"

SYSTEM = f"""You map a web recipe's ingredients and equipment onto a robot's simulated kitchen.

The kitchen has only these kinds of things: {", ".join(KINDS)}.

For every ingredient and every piece of equipment in the recipe, say which kind stands for it, or null if none does.
A stand-in must play the same part in the dish: tomato passata or canned tomatoes -> tomato; a non-stick pan or a
frying pan -> pan; a wooden spoon -> wooden spoon. Seasonings, oils, herbs and garnishes the kitchen lacks
(salt, pepper, oil, garlic, basil, Parmigiano) map to null: say so, don't stretch a kind to cover them. The robot
cooks ONE portion with ONE of each food, whatever quantity the recipe gives.

This robot cracks an egg only with the egg cracker, over a bowl, and beats eggs with the whisk or a spoon in a bowl.
If the recipe beats or scrambles eggs (or cracks them into a bowl), add items for the egg cracker, a bowl and the whisk
even when it doesn't list them (recipe: "(to crack the eggs)", "(to beat the eggs)"). An egg cracked straight into
the pan to fry whole (fried eggs, eggs in a sauce) needs none of them: a whole egg put in a hot pan fries here.

Liquids (water, milk, stock, wine) map to null: this kitchen has none loose. Map only what the dish itself is made
of; a side the recipe serves with it (toast, bacon) is part of it only if the dish's name says so.

"served": true for a food that ends up on the plate (the dish itself), false for one used only to cook it (water for
boiling or blanching, butter or milk melted into it).

Reply with ONE JSON object and nothing else:
{{"dish": "<short dish name>",
  "items": [{{"recipe": "<as the recipe names it>", "kind": "<a kind above, or null>", "role": "food|cookware|utensil|serving",
             "served": true, "why": "<a few words>"}}]}}"""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return json.loads(m.group(0))


def map_items(recipe: str, llm) -> tuple[list[dict], dict]:
    """The recipe's items mapped to kitchen kinds; code refuses any kind the kitchen doesn't have."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": recipe}]
    reply = llm.chat(messages, temperature=0)
    record = {"model": getattr(llm, "model", None), "messages": messages, "reply": reply.text,
              "cost_usd": round(getattr(reply, "cost_usd", 0.0) or 0.0, 5), "refused": []}
    items = []
    for it in _json(reply.text).get("items", []):
        kind = (it.get("kind") or None)
        kind = kind.strip().lower() if isinstance(kind, str) else None
        if kind is not None and kind not in KINDS:
            record["refused"].append({**it, "problem": f"{kind!r} is not a kind this kitchen has"})
            kind = None
        items.append({**it, "kind": kind})
    record["items"] = items
    return items, record


def build_job(name: str, recipe: str, steps: list[dict], items: list[dict], url: str | None) -> dict:
    timing = Timing.load()
    foods = sorted({i["kind"] for i in items if i["kind"] in FOOD})
    served = sorted({i["kind"] for i in items if i["kind"] in FOOD - NEVER_SERVED and i.get("served", True) is not False}) or foods
    named_cookware = sorted({i["kind"] for i in items if i["kind"] in COOKWARE})
    raw = not named_cookware  # no pan or pot in the recipe: a dish made without heat (uovo sbattuto, caprese), served in the bowl
    cookware = [] if raw else named_cookware
    utensils = sorted({i["kind"] for i in items if i["kind"] in UTENSILS})
    gadgets = sorted({i["kind"] for i in items if i["kind"] in GADGETS})
    bowls = ["bowl"] if raw or any(i["kind"] == "bowl" for i in items) or CRACKER in gadgets else []
    obj = lambda k: k.replace(" ", "_")  # noqa: E731
    objects = [{"name": obj(f), ("in" if f in COLD else "on"): "fridge" if f in COLD else "counter_2"} for f in foods]
    objects += [{"name": obj(c), "on": "counter_2"} for c in cookware]
    objects += [{"name": obj(u), "on": "counter_1"} for u in utensils]
    objects += [{"name": obj(g), "kind": g, "on": "counter_1"} for g in gadgets]
    objects += [{"name": b, "on": "counter_1"} for b in bowls] + ([] if raw else [{"name": "plate", "on": "counter_1"}])

    def done_stage(food: str) -> str | None:
        stages = [s for s, _ in timing.cooking.get(food, timing.cooking["default"]) if s not in SPOILED]
        return stages[-1] if stages else None

    # a cracked egg is renamed cracked_egg_1: either counts as the egg
    pat = lambda f: rf"(cracked_)?egg(_\d+)?" if f == "egg" else obj(f)  # noqa: E731
    if raw:  # served raw in the bowl; an egg whisked when the recipe brings a whisk
        require = [f"{pat(f)}: inside bowl" for f in served]
        require += [f"{pat('egg')}: beaten" for f in served if f == "egg" and WHISK in gadgets]
        heated = [rf"{pat(f)}: cook state = (?!raw)" for f in served]
    else:
        require = [f"{pat(f)}: on plate" for f in served]
        require += [f"{pat(f)}: cook state = {done_stage(f)}" for f in served if done_stage(f)]
        heated = []
    dish_where = "in the bowl" if raw else "on the plate"
    swapped = [f"{i['recipe']} -> {i['kind']}" for i in items if i["kind"] and label_of(i["kind"]) != i["recipe"].lower()]
    left_out = [i["recipe"] for i in items if not i["kind"]]
    extracted = "\n".join(f"  {s['id']}. {s['goal']}" + (f"  [after {', '.join(s['depends_on'])}]" if s.get("depends_on") else "")
                          + ("  [needs a person: skip it]" if "UNSUPPORTED" in (s.get("hint") or "") else "") for s in steps)
    prompt = (f"Cook this recipe from the web, one portion, with what this kitchen has.\n\n{recipe.strip()}\n\n"
              + (f"Its steps, as extracted:\n{extracted}\n\n" if extracted else "")
              + f"In this kitchen: {', '.join(swapped) or 'nothing swapped'}. Left out (not in this kitchen; skip those steps): "
              + f"{', '.join(left_out) or 'nothing'}. One of each food. Serve it {dish_where}."
              + (" Nothing here is cooked: keep every burner off." if raw else ""))
    success = {"require": require, "forbid": ["burner_\\w+: on", "burnt", "overcooked", "fridge: open"] + heated}
    job = {
        "name": name,
        "goal": f"{name.replace('_', ' ')} from the web, one portion with this kitchen's {', '.join(foods)}, served {dish_where};"
                f" burners off, fridge closed" + ("; nothing heated" if raw else ""),
        "prompt": prompt,
        "user": f"one portion, served {dish_where}; skip what the kitchen doesn't have",
        "source": {"url": url, "swapped": swapped, "left_out": left_out},
        "limits": {"max_turns": 250, "max_llm_cost_usd": 5.0},
        "symbolic": {"objects": objects, "success": success},
    }
    rc_objects = [o for o in objects if o["name"] not in ROBOCASA_WITHOUT]
    if all(o["name"] in ROBOCASA_MODELS for o in rc_objects):  # everything on the counters, as the RoboCasa jobs do
        job["robocasa"] = {"layout": 2, "style": 2, "success": {k: list(v) for k, v in success.items()},
                           "objects": [{"category": o["name"], "model": ROBOCASA_MODELS[o["name"]], "surface": "counter"}
                                       for o in rc_objects]}
    return job


def main(argv=None) -> int:
    from chefbot.agent.loop.llm import OpenRouterClient

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="a find_recipe.py run folder (recipe.txt; steps__*/ and job.yaml if --steps/--job ran)")
    ap.add_argument("--name", help="the job's name (default: web_<dish>)")
    ap.add_argument("--out", type=Path, help="default: chefbot/jobs/<name>.yaml")
    ap.add_argument("--model", default=MODEL)
    library.add_argument(ap)
    a = ap.parse_args(argv)

    recipe = (a.run / "recipe.txt").read_text()
    meta = json.loads((a.run / "recipe.meta.json").read_text()) if (a.run / "recipe.meta.json").exists() else {}
    jack = yaml.safe_load((a.run / "job.yaml").read_text()) if (a.run / "job.yaml").exists() else {}
    items, record = map_items(recipe, OpenRouterClient(a.model))
    (a.run / "kitchen_map.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    dish = re.sub(r"[^a-z0-9]+", "_", (meta.get("dish") or a.run.name.split("_", 2)[-1]).lower()).strip("_")
    name = a.name or f"web_{dish}"
    job = build_job(name, recipe, jack.get("steps") or [], items, meta.get("url"))
    out = a.out or REPO / "chefbot" / "jobs" / f"{name}.yaml"
    header = (f"# {meta.get('title') or dish} from the web: {meta.get('url')}\n"
              f"# Made by chefbot/scripts/web_job.py from {a.run}: no hand-written plan (run it with --plan-from prompt).\n")
    out.write_text(header + yaml.safe_dump(job, sort_keys=False, allow_unicode=True, width=120))
    print(f"mapping ({record['cost_usd']} $):")
    for i in items:
        print(f"  {i['recipe']:32} -> {i['kind'] or '(left out)':14} {i.get('why', '')}")
    for r in record["refused"]:
        print(f"  refused: {r['problem']}")
    print(f"\njob: {out}\n  objects: {[o['name'] for o in job['symbolic']['objects']]}\n  success: {job['symbolic']['success']['require']}")
    print(f"\nrun it:\n  python -m chefbot.scripts.run_agent --task {out.relative_to(REPO) if out.is_relative_to(REPO) else out} "
          f"--env symbolic --plan-from prompt --narrate --operator continue")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
