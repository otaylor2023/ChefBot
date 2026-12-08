"""Write skills/chefbot_robocasa.yaml (the RoboCasa capability profile our UI loads as a cook) and
fixtures/kitchens/chefbot_robocasa.json (the RoboCasa kitchen as a UI setup): what the RoboCasa kitchen offers a recipe, FROM ChefBot's code and its
chefbot library (chefbot/libraries/chefbot: kitchen_robocasa.yaml, skills_robocasa.yaml, timing.yaml) plus the
skill and tool manifests whose envs include robocasa. Kept separate from the symbolic-kitchen constraints
(chefbot_sim_constraints.yaml) and from the real robot's profile (chefbot_real).

"available in code" comes from the files; "verified in execution" is the evidence the ChefBot team recorded (commit,
test or run), copied here with its source. It is NOT re-verified on this Mac (RoboCasa is not installed here).

    PYTHONPATH=<ChefBot checkout> <ChefBot venv>/bin/python sim_integration/dump_robocasa_profile.py
"""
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


def main():
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    # the source commit's date: the kitchen as that code defines it
    committed = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%cI", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    skills = yaml.safe_load((REPO / "chefbot/libraries/chefbot/skills_robocasa.yaml").read_text())
    kitchen = yaml.safe_load((REPO / "chefbot/libraries/chefbot/kitchen_robocasa.yaml").read_text())
    timing = yaml.safe_load((REPO / "chefbot/libraries/chefbot/timing.yaml").read_text())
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
        "name": "chefbot_robocasa",
        "version": f"{commit}",
        "environment": "simulation",
        "agent": "ChefBot LLM planner + executor in RoboCasa (PandaOmron)",
        "default_status": "unsupported",
        "evidence": [f"generated from ChefBot {branch}@{commit} by sim_integration/dump_robocasa_profile.py; "
                     "verbs = chefbot/libraries/chefbot/skills_robocasa.yaml"],
        "generated_by": "sim_integration/dump_robocasa_profile.py",
        "scope": "RoboCasa simulation only; NOT the symbolic kitchen (chefbot_sim_constraints.yaml), NOT the real robot",
        "source": {"repo": "ChefBot", "branch": branch, "commit": commit, "library": "chefbot",
                   "files": ["chefbot/libraries/chefbot/{library,kitchen_robocasa,skills_robocasa,timing}.yaml",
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
    foods = out["food_with_a_3d_model"]
    kitchen_fixture = {
        "id": "kitchen-chefbot-robocasa", "version": 1, "captured_at": committed, "capability_profile": "chefbot_robocasa",
        "notes": [f"GENERATED from ChefBot {branch}@{commit} (sim_integration/dump_robocasa_profile.py): the RoboCasa "
                  "kitchen, layout 2. Only foods with a 3D model the robot can spawn and hold; ONE of each, whatever a "
                  "recipe asks for. No liquids, salt, pepper or oil; no knife or cutting board.",
                  "SIMULATION: nothing here is a real pantry."],
        "staples": [],
        "ingredients": [{"name": f.replace("_", " "), "quantity": 1, "state": "whole"} for f in foods],
        "equipment": FIXTURES + [EQUIPMENT_WORDS[e] for e in out["equipment_with_a_3d_model"] if e in EQUIPMENT_WORDS],
    }
    import json
    KITCHEN_OUT.write_text(json.dumps(kitchen_fixture, indent=1) + "\n")
    OUT.write_text("# GENERATED from ChefBot's code and library; do not edit by hand (rerun dump_robocasa_profile.py)\n"
                   + yaml.safe_dump(out, sort_keys=False, width=120, allow_unicode=True))
    print(f"wrote {OUT} from ChefBot {branch}@{commit}: {len(actions)} actions")


if __name__ == "__main__":
    main()
