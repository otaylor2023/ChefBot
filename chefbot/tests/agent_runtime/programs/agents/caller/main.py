"""An agent-v1 agent for the runtime's tests: calls skills, runs a monitor, cancels, rides out the robot going offline."""

import time

import numpy as np


def z(robot):
    return float(np.array(robot.proprio()["flange_pose_root"])[2, 3])


def run(robot, mode="call"):
    if mode == "call":
        mid = robot.monitor("watch", step_m=0.005)
        r = robot.call("nudge", dz=-0.03, n=30)
        time.sleep(0.5)
        evs = robot.events()
        robot.monitor_stop(mid)
        return {"ok": bool(r["ok"]), "call": r, "events": [e["type"] for e in evs]}
    if mode == "refused":  # while a callee holds the robot, the caller's act is refused
        t = robot.call_start("slow")
        time.sleep(0.5)
        try:
            robot.act_arm([[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0]])
            refused = None
        except RuntimeError as e:
            refused = str(e)
        res = robot.call_cancel(t)
        return {"ok": True, "refused": refused, "cancelled": res}
    if mode == "cancel":
        t = robot.call_start("slow")
        time.sleep(2.0)
        z_cancel = z(robot)
        res = robot.call_cancel(t)
        time.sleep(1.5)
        z_after = z(robot)
        time.sleep(1.0)
        return {"ok": True, "result": res, "z_cancel": z_cancel, "z_after": z_after, "z_later": z(robot)}
    if mode == "offline":
        seen, err = [], None
        t_end = time.time() + 20
        while time.time() < t_end and "robot_online" not in seen:
            for e in robot.events(wait_s=0.5):
                seen.append(e["type"])
                if e["type"] == "robot_offline":
                    try:
                        robot.act_arm([[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0]])
                    except RuntimeError as ex:
                        err = str(ex)
        r = robot.call("nudge", dz=-0.01, n=10)  # control is back
        return {"ok": True, "seen": seen, "act_while_offline": err, "after": r}
    raise ValueError(mode)
