"""A monitor: watches the flange's height (proprio only) and emits "moved" each time it has gone 5 mm further."""

import time

import numpy as np


def run(robot, step_m=0.005, every_s=0.1):
    z0 = float(np.array(robot.proprio()["flange_pose_root"])[2, 3])
    n = 0
    robot.emit("watching", z0=z0)
    while True:
        z = float(np.array(robot.proprio()["flange_pose_root"])[2, 3])
        k = int(abs(z - z0) // step_m)
        if k > n:
            n = k
            robot.emit("moved", dz=round(z - z0, 4))
        time.sleep(every_s)
