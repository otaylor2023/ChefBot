"""gripper_check: open and close the Franka Hand through chefbot-v1 (gripper_move / gripper_grasp) while the arm holds
its joints, and report the measured width after each command. No models, no cameras."""


def _hold(robot, seconds):
    """Hold the arm at its current joints for `seconds` (15 Hz rows), the gripper column matching the last command so
    the hold itself sends no gripper command."""
    p = robot.proprio()
    q = list(p["arm_q"])
    g = 1.0 if p.get("gripper_closed_cmd") else 0.0
    n = max(1, int(round(seconds * 15)))
    robot.act_joints([q + [g]] * n)
    return robot.proprio()


def run(robot, mode: str = "both", wait_s: float = 2.5, force_n: float = 10.0, close_width: float = 0.0):
    plan = [("move", 0.08)]
    if mode in ("move", "both"):
        plan += [("move", float(close_width)), ("move", 0.08)]
    if mode in ("grasp", "both"):
        plan += [("grasp", force_n), ("move", 0.08)]
    p = robot.proprio()
    width = float(p["gripper_width_m"])
    robot.log("start width", round(width, 4), "command", p.get("gripper_command"))
    steps, ok = [], True
    for cmd, val in plan:
        if cmd == "move":
            robot.gripper_move(val, 0.05)
            want = val
        else:
            robot.gripper_grasp(val, 0.05)
            want = 0.0
        p = _hold(robot, wait_s)
        new = float(p["gripper_width_m"])
        moved = new - width
        hit = abs(new - want) < 0.01
        ok = ok and hit
        steps.append({"cmd": f"{cmd} {val}", "width_m": round(new, 4), "moved_m": round(moved, 4), "reached": hit})
        robot.log(cmd, val, "width", round(new, 4), "moved", round(moved, 4), "reached" if hit else "NOT reached",
                  "command", p.get("gripper_command"))
        width = new
    return {"ok": ok, "steps": steps, "reason": "" if ok else "the fingers did not reach a commanded width"}
