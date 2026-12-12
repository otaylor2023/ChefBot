import json
import spoon as utensil


def run(robot, stage="roundtrip", spoon="spoon", grasp=None, force_n=50.):
    if isinstance(grasp, str):
        grasp = json.loads(grasp) if grasp else None
    if stage == "recover" and grasp:
        return utensil.recover(robot, grasp, spoon)
    if stage == "return" and grasp:
        return utensil.put_back(robot, grasp)
    if stage not in ("roundtrip", "pickup"):
        return {"ok": False, "reason": "use pickup, roundtrip, or return/recover with saved grasp"}
    result = utensil.pickup(robot, spoon, force_n=force_n)
    if result.get("retry") and not result["ok"]:
        result = utensil.pickup(robot, spoon, force_n=force_n)
    if stage == "roundtrip" and result["ok"]:
        return utensil.put_back(robot, result["grasp"])
    return result
