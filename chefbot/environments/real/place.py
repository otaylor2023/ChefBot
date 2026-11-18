"""Named base poses on a real map, from mocap: mark where the base is now, list a map's places.

    python -m chefbot.environments.real.place mark fridge_left --map maps/src_kitchen_work [--note "..."]
    python -m chefbot.environments.real.place show --map maps/src_kitchen_work

mark reads the base's world pose from mocap (the onboard server, environments/real/config.yaml's url: up.sh's
tunnel) and saves it in the map's marked.yaml (build_map.save_mark: kept when the map is rebuilt). run_real
--start-at NAME --map DIR drives the base there before a skill.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from chefbot.environments.real.build_map import load_places, save_mark


def mocap_pose(samples: int = 10):
    from chefbot.environments.real.env import RealEnv

    env = RealEnv.from_config(np.eye(4), require_base=False)
    try:
        poses = []
        for _ in range(samples * 3):
            s = env.get_state()
            m = s.localization.pose if s.localization is not None else None
            if m is not None:
                poses.append((m.x, m.y, m.yaw))
            if len(poses) >= samples:
                break
            time.sleep(0.05)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    if not poses:
        raise SystemExit("no mocap pose: is the mocap publisher up and the base tracked?")
    P = np.array(poses)
    yaw = math.atan2(np.mean(np.sin(P[:, 2])), np.mean(np.cos(P[:, 2])))
    return float(P[:, 0].mean()), float(P[:, 1].mean()), yaw, float(P[:, :2].std(axis=0).max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("mark", help="save where the base is now as NAME")
    mk.add_argument("name")
    mk.add_argument("--map", required=True)
    mk.add_argument("--note", default="")
    sh = sub.add_parser("show", help="a map's places")
    sh.add_argument("--map", required=True)
    a = ap.parse_args()
    if a.cmd == "mark":
        x, y, yaw, spread = mocap_pose()
        place = {"x": round(x, 4), "y": round(y, 4), "yaw_deg": round(math.degrees(yaw), 2),
                 "marked": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": a.note or "marked by place mark (mocap)"}
        path = save_mark(a.map, a.name, place)
        print(f"{a.name}: ({x:.4f}, {y:.4f}) facing {math.degrees(yaw):.2f} deg (mocap spread {spread * 1000:.1f} mm) -> {path}")
    else:
        for name, p in sorted(load_places(a.map).items()):
            print(f"{name:24s} ({p['x']:.3f}, {p['y']:.3f}) facing {p['yaw_deg']:.1f} deg")


if __name__ == "__main__":
    main()
