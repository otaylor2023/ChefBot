"""A chefbot-v1 skill: a long slow move (for cancelling): the flange down 10 cm over 20 s, arm only."""

import numpy as np


def run(robot):
    p = robot.proprio()
    F = np.array(p["flange_pose_root"])
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(F[:3, :3]).as_quat()
    n = 300
    rows = [[F[0, 3], F[1, 3], F[2, 3] - 0.10 * (k + 1) / n, w, x, y, z, 0.0] for k in range(n)]
    robot.act_arm(rows)
    return {"ok": True}
