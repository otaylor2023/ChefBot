"""A chefbot-v1 skill: the flange down dz (root frame) over n steps, arm only."""

import numpy as np


def run(robot, dz=-0.03, n=20):
    p = robot.proprio()
    F = np.array(p["flange_pose_root"])
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(F[:3, :3]).as_quat()
    rows = [[F[0, 3], F[1, 3], F[2, 3] + dz * (k + 1) / n, w, x, y, z, 0.0] for k in range(n)]
    r = robot.act_arm(rows)
    return {"ok": True, "z0": float(F[2, 3]), "z1": float(np.array(r["proprio"]["flange_pose_root"])[2, 3])}
