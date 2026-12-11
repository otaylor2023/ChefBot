"""Bind each recipe (published, and its explicit adapted variant if any) to the simulator; write the reports and,
when executable, the job and script. No simulator import. Also builds the negative cases.

    ~/.venvs/recipe_agent/bin/python sim_integration/bind.py
"""
import copy, json, sys
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recipe_ir.to_sim import bind  # noqa: E402

SCENES = {"R1_scrambled_eggs": "scrambled_eggs", "R2_zaatar_fried_eggs": "fried_egg",
          "R3_soft_boiled_eggs": "full_pantry", "R4_chinese_steamed_eggs": "full_pantry",
          "R5_caramelized_onions": "full_pantry"}
ADAPT = yaml.safe_load((HERE / "adaptations.yaml").read_text())


def scene(name):
    return yaml.safe_load((HERE / "scenes" / f"{name}.yaml").read_text())


def drop(sc, name):
    sc = copy.deepcopy(sc); sc["objects"] = [o for o in sc["objects"] if o["name"] != name]; return sc


def write(d, tag, rep):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"binding_{tag}.json").write_text(json.dumps(rep, indent=1, default=list))
    if rep["executable"]:
        (d / f"job_{tag}.yaml").write_text(yaml.safe_dump(rep["job"], sort_keys=False, width=120))
        (d / f"script_{tag}.json").write_text(json.dumps(rep["script"]))
        (d / f"truth_{tag}.json").write_text(json.dumps({t["sim_done_when"]: t.get("truth", []) for t in rep["steps"]
                                                         if t.get("sim_done_when")}, indent=1))


def summary(tag, rep):
    b = "; ".join(f"[{x['kind']}] {x['subject']}: {x['why'][:80]}" for x in rep["blockers"][:5])
    print(f"  {tag:<34} {'EXECUTABLE' if rep['executable'] else 'BLOCKED':<10} {rep['variant']:<9} {b}")


def main():
    for rid, sc_name in SCENES.items():
        d = HERE / "recipes" / rid
        actions = json.loads((d / "actions.json").read_text())
        print(rid)
        rep = bind(actions, scene(sc_name)); write(d, "published", rep); summary("published", rep)
        if rid in ADAPT:
            rep = bind(actions, scene(sc_name), ADAPT[rid]); write(d, "adapted", rep); summary("adapted", rep)
    # negative cases: the R1 adapted variant against broken scenes, and with an unsupported step kept
    d = HERE / "recipes" / "R1_scrambled_eggs"
    actions = json.loads((d / "actions.json").read_text())
    base = scene("scrambled_eggs")
    keep_season = copy.deepcopy(ADAPT["R1_scrambled_eggs"])
    keep_season["omit_steps"] = [x for x in keep_season["omit_steps"] if x["id"] != "s11"]
    keep_season["omit_ingredients"] = [x for x in keep_season["omit_ingredients"] if x["id"] not in ("sea_salt", "black_pepper")]
    negs = {"N1_missing_ingredient_no_milk": (drop(base, "milk"), ADAPT["R1_scrambled_eggs"]),
            "N2_insufficient_quantity_2_eggs": (drop(base, "egg_3"), ADAPT["R1_scrambled_eggs"]),
            "N3_missing_equipment_no_egg_cracker": (drop(base, "egg_cracker"), ADAPT["R1_scrambled_eggs"]),
            "N4_unsupported_operation_season_kept": (base, keep_season)}
    print("negative cases (R1 adapted)")
    nd = HERE / "negative"
    for tag, (sc, ad) in negs.items():
        rep = bind(actions, sc, ad); write(nd / tag, "case", rep); summary(tag, rep)
        (nd / tag / "scene.yaml").write_text(yaml.safe_dump(sc, sort_keys=False))


if __name__ == "__main__":
    main()
