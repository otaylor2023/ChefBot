"""Write skills/chefbot_sim_constraints.yaml FROM the simulator's code (the authoritative source), so the recipe
side never hand-copies what the sim accepts. Run it with the ChefBot environment against a ChefBot checkout:

    PYTHONPATH=<chefbot checkout> <chefbot venv>/bin/python sim_integration/dump_constraints.py

It imports chefbot.environments.symbolic (world.py, timing.yaml, kitchens/default.yaml) and the registered skills
and tools, and records the checkout's commit. Nothing here moves a robot or builds a scene.
"""
import subprocess, sys
from pathlib import Path

import yaml

import chefbot
from chefbot.environments.symbolic import world as W

OUT = Path(__file__).resolve().parents[1] / "skills" / "chefbot_sim_constraints.yaml"
REPO = Path(chefbot.__file__).resolve().parents[1]


def main():
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "chefbot"], capture_output=True, text=True).stdout.strip())
    timing = yaml.safe_load(W.TIMING_PATH.read_text())
    kitchen = yaml.safe_load((W.KITCHENS / "default.yaml").read_text())
    skills = {}
    for f in sorted((REPO / "chefbot" / "skills").glob("*/robotapi_v1/skill.yaml")):
        s = yaml.safe_load(f.read_text())
        if "symbolic" in (s.get("envs") or []):
            skills[s["name"]] = sorted((s.get("args") or {}).keys())
    tools = {}
    for f in sorted((REPO / "chefbot" / "tools").glob("*/*.yaml")):
        t = yaml.safe_load(f.read_text())
        tools[t["name"]] = sorted((t.get("parameters") or {}).keys())
    accepts = {k: (sorted(v) if v is not None else "anything") for k, v in W.ACCEPTS.items()}
    out = {
        "name": "chefbot_sim_constraints",
        "generated_by": "sim_integration/dump_constraints.py",
        "source": {"repo": "ChefBot", "commit": commit, "dirty": dirty,
                   "files": ["chefbot/environments/symbolic/world.py", "chefbot/environments/symbolic/timing.yaml",
                             "chefbot/environments/symbolic/kitchens/default.yaml", "chefbot/skills/*/robotapi_v1/skill.yaml",
                             "chefbot/tools/*/*.yaml"]},
        "food_kinds": sorted(W.FOOD),
        "cookware": sorted(W.COOKWARE),
        "containers": sorted(W.CONTAINERS),
        "lower_targets": sorted(W.LOWER_TARGETS),
        "utensils": sorted(W.UTENSILS),
        "trigger_tools": {"egg cracker": "holds one egg; squeeze cracks it into what it is lowered over; the shell stays in the cracker",
                          "whisk": "ELECTRIC whisk: runs while squeezed; beats cracked eggs it is lowered into; lifting it out running splatters"},
        "accepts": accepts,
        "openable": sorted(W.OPENABLE),
        "powered": sorted(W.POWERED),
        "unpickable": sorted(W.UNPICKABLE),
        "object_state": "objects are discrete things with a kind, a place, heat seconds and a cook stage; no amounts, "
                        "no preparation state (cut, sliced, melted), no seasoning; cracked egg is the only made-on-the-spot food",
        "cooking_stages_s": timing["cooking"],
        "whisk": timing["whisk"],
        "safety": timing["safety"],
        "robot_timing_s": timing["robot"],
        "default_kitchen_fixtures": {k: {kk: vv for kk, vv in v.items() if kk in ("burners", "kind", "width")} for k, v in kitchen["fixtures"].items()},
        "slot_m": W.SLOT,
        "slot_rule": "objects directly on/in a fixture take 0.25 m slots across its width (World._free_slot); "
                     "World.add does NOT reject a full fixture: the extra object gets a NaN position and is never seen",
        "skills": skills,
        "tools": tools,
    }
    OUT.write_text("# GENERATED from the simulator's code; do not edit by hand (rerun dump_constraints.py)\n"
                   + yaml.safe_dump(out, sort_keys=False, width=120))
    print(f"wrote {OUT} from ChefBot {commit}{' (dirty)' if dirty else ''}: {len(skills)} skills, {len(tools)} tools")


if __name__ == "__main__":
    sys.exit(main())
