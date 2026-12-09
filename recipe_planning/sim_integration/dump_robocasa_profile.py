"""Write skills/chefbot_robocasa.yaml (the RoboCasa capability profile our UI loads as a cook) and
fixtures/kitchens/chefbot_robocasa.json (the RoboCasa kitchen as a UI setup): what the RoboCasa kitchen offers a recipe, FROM ChefBot's code and its
chefbot library (chefbot/libraries/chefbot: kitchen_robocasa.yaml, skills_robocasa.yaml, timing.yaml) plus the
skill and tool manifests whose envs include robocasa. Kept separate from the symbolic-kitchen constraints
(chefbot_sim_constraints.yaml) and from the real robot's profile (chefbot_real).

"available in code" comes from the files; "verified in execution" is the evidence the ChefBot team recorded (commit,
test or run), copied here with its source. It is NOT re-verified on this Mac (RoboCasa is not installed here).

    PYTHONPATH=<ChefBot checkout> <ChefBot venv>/bin/python sim_integration/dump_robocasa_profile.py
    ... dump_robocasa_profile.py --library chefbot_abstract    -> skills/chefbot_robocasa_abstract.yaml and
        fixtures/kitchens/chefbot_robocasa_abstract.json (ABSTRACT cooking mode: + cut, add_ingredient and the
        finite pantry, chefbot/libraries/chefbot_abstract/pantry.yaml). The chefbot_robocasa files are not touched.
"""
import argparse
import subprocess
from pathlib import Path

import yaml

import chefbot

REPO = Path(chefbot.__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / "skills" / "chefbot_robocasa.yaml"
KITCHEN_OUT = Path(__file__).resolve().parents[1] / "fixtures" / "kitchens" / "chefbot_robocasa.json"
# RoboCasa fixtures in layout 2 (the layout the jobs use) and the 3D-model equipment, in the UI's equipment words
FIXTURES = ["stovetop", "oven", "microwave", "toaster", "fridge"]
EQUIPMENT_WORDS = {"pan": "nonstick pan", "saucepan": "saucepan", "saucepan_lid": "saucepan lid", "bowl": "bowl",
                   "plate": "plate", "whisk": "whisk", "wooden_spoon": "wooden spoon"}

# How each RoboCasa action is carried out (chefbot/robot/robot.py, environments/robocasa/fixture_actuator.py):
# "physical" = the arm or base moves in MuJoCo and physics decides the outcome; "scripted" = the simulator's state is
# set directly once the robot is in reach (no arm motion).
HOW = {
    "go_to": "physical: base path planning and driving (holonomic PandaOmron base)",
    "align": "physical: base fine positioning in front of a target",
    "pick_up": "physical: grasp proposal, arm approach, 2F-85 gripper close; can slip or close on nothing",
    "place": "physical: placement proposal, arm lowers and opens",
    "lower_into": "physical: the held tool lowered into a container",
    "stir": "physical: arm stirring motion with the held utensil for `seconds`",
    "lift_out": "physical",
    "pour": "physical: the held container tipped over a target",
    "open": "SCRIPTED: door joint set (fridge, microwave, oven, dishwasher)",
    "close": "SCRIPTED: door joint set",
    "turn_on": "SCRIPTED: burner knob / appliance state set",
    "turn_off": "SCRIPTED",
    "cover": "SCRIPTED: a lid set over a pot/saucepan opening (environments/robocasa/lids.py)",
    "uncover": "SCRIPTED: the lid set beside the pot",
    "crack": "SCRIPTED: the HELD egg body moved onto the vessel floor, tinted yellow, marked cracked (crack.py); "
             "no shell, no spreading, one egg stays one body",
    "cut": "ABSTRACT: after a physical align (base at rest, food within reach, gripper empty) the food's preparation "
           "state is set to cut (style kept); no knife, no pieces, mesh unchanged (environments/abstract_ops.py)",
    "add_ingredient": "ABSTRACT: after a physical align to the container (gripper empty) a measured amount of a pantry "
                      "item moves from the finite pantry into the container's contents; nothing rendered",
    "drain": "ABSTRACT: after a physical align to the pot (gripper empty) everything but its water moves into another "
             "container and is marked drained; no sieve, no liquid rendered",
    "squeeze": "manifest lists robocasa, but robot.py has no RoboCasa implementation (returns UNSUPPORTED); no trigger gadgets",
    "release": "manifest lists robocasa, but robot.py has no RoboCasa implementation (returns UNSUPPORTED)",
}
# Evidence recorded by the ChefBot team (not re-run here).
VERIFIED = {
    "pick_up/place counter objects": "test_pick_success_rates_from_a_counter; Tier B scripted cooks deeb880 (potato, onion, "
                                     "zucchini, bell pepper, chicken breast, hotdog bun, banana, kiwi, strawberry)",
    "open/close fridge": "test_open_and_close_the_fridge; tomato_egg_fridge fad9637 (layouts 2, 5, 6, 10, 25, 39 open; 7 does not)",
    "burners on/off, cooking while idle": "test_burners_are_on_the_map_..., test_food_in_a_pan_on_a_lit_burner_cooks_...",
    "empty lit burner turned off": "test_an_empty_lit_burner_is_turned_off",
    "pour from a held pan into a bowl": "test_food_rides_in_a_held_pan_and_pours_into_a_bowl",
    "crack into saucepan/pan/bowl": "test_an_egg_cracked_into_a_saucepan_cooks_as_a_cracked_egg_...; 8a39c37",
    "beat (whisk in bowl), scramble (stir in hot pan)": "test_a_cracked_egg_whisked_in_a_bowl_is_beaten_and_stirred_in_a_hot_pan_scrambled",
    "cover/uncover saucepan": "test_a_lid_covers_a_saucepan_its_food_heats_faster_...",
    "toaster/oven/microwave": "test_the_toaster_toasts_..., test_the_oven_and_microwave_turn_on_and_off_...",
    "frittata objects (cheese, whisk)": "1511e1a: cheese picked and set on a plate, whisk lowered/stirred/lifted, layout 2 seed 0",
    "uova in purgatorio (fry whole egg)": "skills_robocasa.yaml cook/fry note, 27 Nov",
}
NOT_POSSIBLE = {
    "cut": "rigid bodies only: nothing turns into pieces (no knife skill, no cut state). A cut skill is NOT in the code",
    "season / garnish": "no shaker or sprinkle skill; salt, pepper, spices are not objects",
    "oil / liquids": "no liquids: oil, water, milk, stock cannot be poured or held (drain unsupported)",
    "melt": "no melted state",
    "cool / chill": "the robot can wait; the kitchen has no cooled state",
    "knead / shape / blend / measure / portion / prepare_container": "unsupported",
    "heat level / oven temperature": "burners on/off only; oven one setting (~180 C), no temperature",
    "quantities": "one body per food object; the job pipeline cooks ONE of each food whatever the recipe says",
    "flip / transfer a cooked dish as one piece": "no skill (frittata flip skipped)",
    "fish, shrimp": "no model that the gripper holds (every one tried slipped)",
    "simultaneous actions": "one arm, one gripper; one motion at a time (wait / get_status / stop); timers run in parallel",
}


# The abstract actions, as a spec the UI and the converter show (environments/abstract_ops.py is the code).
ABSTRACT_ACTIONS = {
    "cut": {
        "params": {"id": "a visible modelled food", "style": " | ".join(__import__("chefbot.environments.abstract_ops", fromlist=["CUT_STYLES"]).CUT_STYLES)},
        "requires": ["the food is a modelled food in the kitchen", "raw (cook state raw)", "not in the gripper",
                     "not in cookware on the heat", "not already cut", "the base at rest, the food within arm reach, the gripper empty"],
        "transition": "food.preparation = cut(style)",
        "fails": ["not_food", "held", "heating", "cooked", "already_cut", "invalid_arguments (style)", "unreachable",
                  "already_holding"],
        "verified_by": "fact '<food>: cut (<style>, abstract)' and the job's 'dish needs <food> cut (<style>): met'",
        "rendered": "the robot's approach and alignment only; the food's mesh does not change",
        "state_only": "the cut state",
    },
    "add_ingredient": {
        "params": {"item": "a pantry item", "amount": "number > 0", "unit": "ml l tsp tbsp cup g kg oz clove count piece pinch",
                   "into": "a visible pan, pot, saucepan, bowl or plate"},
        "requires": ["the item is in the pantry", "amount <= what is left (in the item's unit)", "the unit fits the item",
                     "the destination is a pan, pot, saucepan, bowl or plate, not held, not covered",
                     "the base at rest, the destination within arm reach, the gripper empty"],
        "transition": "pantry[item] -= amount; destination.contents[item] += amount; contents mix into the food in that "
                      "container when it is heated there (cooked in), stirred there, or on a plate",
        "fails": ["missing_ingredient", "insufficient_quantity", "invalid_destination", "invalid_arguments (unit, amount)",
                  "unreachable", "already_holding"],
        "verified_by": "facts '<food>: with <item> (<amount>, cooked in | mixed in raw, abstract)', 'pantry: <item> <left> "
                       "left' and the job's 'dish needs <item> <amount>[ cooked in]: met' over the foods on the plate",
        "rendered": "the robot's approach and alignment only; no bottle, no pour, no liquid",
        "state_only": "the pantry stock, the container's contents, what each food is mixed with",
    },
    "drain": {
        "params": {"id": "a visible pot or saucepan with water in it", "into": "a visible pan, pot, saucepan, bowl or plate"},
        "requires": ["the pot holds water and something else", "the destination is another pan, pot, saucepan, bowl or "
                     "plate, not held, not covered", "the base at rest, the pot within arm reach, the gripper empty"],
        "transition": "every item but the water moves from the pot's contents to the destination's, marked drained; "
                      "drained food no longer sits in boiling water, so it stops cooking",
        "fails": ["nothing_to_drain", "invalid_destination", "unreachable", "already_holding"],
        "verified_by": "facts '<container>: contains <item> (..., drained, abstract)' and the job's 'dish needs <item> "
                       "<stage>, drained: met'",
        "rendered": "the robot's approach and alignment only; no sieve, no lift, no water",
        "state_only": "the containers' contents and the drained mark",
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="chefbot", choices=["chefbot", "chefbot_abstract"])
    lib = ap.parse_args().library
    abstract = lib == "chefbot_abstract"
    pname = "chefbot_robocasa_abstract" if abstract else "chefbot_robocasa"
    out_path = OUT.with_name(f"{pname}.yaml")
    kitchen_out = KITCHEN_OUT.with_name(f"{pname}.json")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    # the source commit's date: the kitchen as that code defines it
    committed = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%cI", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    skills = yaml.safe_load((REPO / ("chefbot/libraries/" + lib + "/skills_robocasa.yaml")).read_text())
    kitchen = yaml.safe_load((REPO / ("chefbot/libraries/" + lib + "/kitchen_robocasa.yaml")).read_text())
    timing = yaml.safe_load((REPO / ("chefbot/libraries/" + lib + "/timing.yaml")).read_text())
    actions = {}
    for f in sorted((REPO / "chefbot" / "skills").glob("*/*/skill.yaml")):
        s = yaml.safe_load(f.read_text())
        if "robocasa" in (s.get("envs") or []):
            actions[s["name"]] = {"version": f.parent.name, "args": sorted((s.get("args") or {}).keys()),
                                  "needs": s.get("needs"), "how": HOW.get(s["name"], "see skill"),
                                  "description": " ".join(str(s.get("description", "")).split())[:400]}
    for name in ("squeeze", "release"):
        actions.setdefault(name, {"how": HOW[name]})
    out = {
        "name": pname,
        "version": f"{commit}",
        "environment": "simulation",
        "agent": "ChefBot LLM planner + executor in RoboCasa (PandaOmron)",
        "default_status": "unsupported",
        "evidence": [f"generated from ChefBot {branch}@{commit} by sim_integration/dump_robocasa_profile.py; "
                     f"verbs = chefbot/libraries/{lib}/skills_robocasa.yaml"],
        "generated_by": "sim_integration/dump_robocasa_profile.py",
        "scope": "RoboCasa simulation only; NOT the symbolic kitchen (chefbot_sim_constraints.yaml), NOT the real robot",
        "source": {"repo": "ChefBot", "branch": branch, "commit": commit, "library": lib,
                   "files": [f"chefbot/libraries/{lib}/{{library,kitchen_robocasa,skills_robocasa,timing}}.yaml",
                             "chefbot/skills/*/*/skill.yaml (envs: robocasa)", "chefbot/robot/robot.py",
                             "chefbot/environments/robocasa/{fixture_actuator,crack,lids,kitchen_state}.py"]},
        "kinds": kitchen["kinds"],
        "food_with_a_3d_model": sorted(x for x in kitchen.get("models", {}) if x.replace("_", " ") in kitchen["kinds"]["food"]),
        "equipment_with_a_3d_model": sorted(x for x in kitchen.get("models", {}) if x.replace("_", " ") not in kitchen["kinds"]["food"]),
        "models": kitchen.get("models"),   # kind -> RoboCasa model path, what a job's robocasa.objects spawn
        "preparation_states_represented": kitchen.get("represents"),
        "spoiled": kitchen.get("spoiled"),
        "verbs": skills["verbs"],
        "actions_in_code": actions,
        "verified_in_execution_by_chefbot_team": VERIFIED,
        "not_possible": NOT_POSSIBLE,
        "cook_stages_s": timing.get("cooking"), "whisk_s": timing.get("whisk"),
        "layouts_note": "layout 2 has an oven; fridges open in layouts 2, 5, 6, 10, 25, 39 (not 7)",
    }
    if abstract:
        pantry_file = yaml.safe_load((REPO / "chefbot/libraries/chefbot_abstract/pantry.yaml").read_text())
        pantry = pantry_file["items"]
        out["mode"] = "abstract"
        out["library"] = lib
        out["abstract"] = {
            "note": "ABSTRACT cooking mode: cut and add_ingredient change state only (nothing rendered); every other "
                    "action is as in chefbot_robocasa. Labelled abstract in the job, the UI and the trace.",
            "actions": ABSTRACT_ACTIONS,
            "pantry": pantry,
            "liquids": pantry_file.get("liquids") or {},
        }
        out["not_possible"] = {k: v for k, v in NOT_POSSIBLE.items() if k not in ("cut", "season / garnish")}
        out["not_possible"]["cut (physical)"] = "no knife skill and no pieces: cut is ABSTRACT here (state only)"
        out["not_possible"]["oil / liquids (physical)"] = ("no liquid physics: pantry liquids are ABSTRACT additions (measured, "
                                                          "finite); no boiling, draining or reducing")
        out["not_possible"].pop("oil / liquids", None)
    foods = out["food_with_a_3d_model"]
    kitchen_fixture = {
        "id": f"kitchen-{pname.replace('_', '-')}", "version": 1, "captured_at": committed, "capability_profile": pname,
        "notes": [f"GENERATED from ChefBot {branch}@{commit} (sim_integration/dump_robocasa_profile.py): the RoboCasa "
                  "kitchen, layout 2. Only foods with a 3D model the robot can spawn and hold; ONE of each, whatever a "
                  "recipe asks for. No liquids, salt, pepper or oil; no knife or cutting board.",
                  "SIMULATION: nothing here is a real pantry."],
        "staples": [],
        "ingredients": [{"name": f.replace("_", " "), "quantity": 1, "state": "whole"} for f in foods],
        "equipment": FIXTURES + [EQUIPMENT_WORDS[e] for e in out["equipment_with_a_3d_model"] if e in EQUIPMENT_WORDS],
    }
    if abstract:
        kitchen_fixture["notes"] = [
            f"GENERATED from ChefBot {branch}@{commit} (sim_integration/dump_robocasa_profile.py --library chefbot_abstract): "
            "the RoboCasa kitchen, layout 2, in ABSTRACT cooking mode. Foods with a 3D model (ONE of each), plus a finite "
            "ABSTRACT pantry (chefbot/libraries/chefbot_abstract/pantry.yaml): items represented only as state.",
            "SIMULATION: nothing here is a real pantry."]
        kitchen_fixture["ingredients"] += [
            {"name": n, "quantity": f"{it['amount']:g} {it['unit']}" if it["unit"] != "count" else it["amount"],
             **({"state": it["form"]} if it.get("form") else {})}
            for n, it in pantry.items()]
    import json
    kitchen_out.write_text(json.dumps(kitchen_fixture, indent=1) + "\n")
    out_path.write_text("# GENERATED from ChefBot's code and library; do not edit by hand (rerun dump_robocasa_profile.py)\n"
                   + yaml.safe_dump(out, sort_keys=False, width=120, allow_unicode=True))
    print(f"wrote {out_path} and {kitchen_out} from ChefBot {branch}@{commit}: {len(actions)} actions")


if __name__ == "__main__":
    main()
