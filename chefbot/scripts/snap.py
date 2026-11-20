"""Read-only: one colour frame from each real camera (wrist, pole) to runs/snaps/<time>_<label>_<cam>.png. Nothing moves.

    python -m chefbot.scripts.snap [label]
"""
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from chefbot.environments.real.env import RealEnv

out = Path(__file__).resolve().parents[2] / "runs" / "snaps"
out.mkdir(parents=True, exist_ok=True)
label = sys.argv[1] if len(sys.argv) > 1 else "snap"
from chefbot.interface import fr3

env = RealEnv.from_config(np.eye(4), require_arm=False, require_base=False, flange_in_base=fr3.flange)  # pose unused
try:
    stamp = time.strftime("%H%M%S")
    for cam in ("wrist", "pole"):
        f = env.get_camera_rgbd(cam)
        p = out / f"{stamp}_{label}_{cam}.png"
        iio.imwrite(p, np.asarray(f.rgb))
        print(p)
finally:
    env.close()
