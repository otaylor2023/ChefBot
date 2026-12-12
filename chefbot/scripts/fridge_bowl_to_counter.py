"""At fridge_shelf with the right door open, fetch the black bowl and set it beside the stove.

Run with python -m chefbot.scripts.fridge_bowl_to_counter. Camera reviews use runtime.review.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from chefbot.environments.real.env import RealEnv
from chefbot.skills.go_to.fridge_bowl_counter_v1.main import deliver
from chefbot.scripts import real_nav as nav
from chefbot.scripts.real_map import load

MAP = nav.REPO / "maps/src_kitchen_work"
PICK = "pick_up/fridge_bowl_v1"


def run_skill(out, skill, *, point_window=False, **args):
    command = [sys.executable, "-u", "-m", "chefbot.runtime.run_real", "--skill", skill, "--no-start-at",
               "--speed", "normal", "--steps", "5000", "--think-s", "360", "--out", str(out)]
    if point_window:
        command.append("--point-window")
    for k, v in args.items():
        command.extend(["--arg", f"{k}={v}"])
    subprocess.run(command, check=True)
    returned = json.loads((out / "result.json").read_text()).get("returned") or {}
    if not returned.get("ok"):
        raise RuntimeError(f"{skill}: {returned}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--click", action="store_true", help="open the pole image for a local placement click")
    options = parser.parse_args()
    _, places = load(MAP)
    shelf = places["fridge_shelf"]
    root = nav.REPO / "runs/real"
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="fridge-bowl-delivery-", dir=root))
    env = RealEnv.from_config(np.eye(4), require_arm=False)
    try:
        loc = env.localization()
        if not loc.live:
            raise RuntimeError("live shelf pose required")
        p = loc.mocap_pose
        if math.hypot(p.x-shelf["x"], p.y-shelf["y"]) > .025 or abs(nav.wrap(p.yaw-math.radians(shelf["yaw_deg"]))) > .05:
            raise RuntimeError("start at fridge_shelf with the right door fully open")
    finally:
        env.close()
    time.sleep(1)
    run_skill(run_dir / "pickup", PICK, stage="retrieve_for_counter")
    time.sleep(1)
    env = RealEnv.from_config(np.eye(4), require_arm=False)
    try:
        result = deliver(env, MAP, run_dir)
        if not result["ok"]:
            raise RuntimeError(result["reason"])
    finally:
        env.close()
    time.sleep(1)
    run_skill(run_dir / "placement", "set_down/v1", where="image", point_window=options.click,
              radius_m=.082, grasp_above_bottom_m=.068, surface_z_m=.416)


if __name__ == "__main__":
    main()
