"""A tick-v1 agent for the runtime's tests: an arm action, a guard that preempts it, an async model call."""

import numpy as np

from tick_v1 import GuardFired


def run(robot, guard_dz=-0.02):
    robot.tick()
    F = np.array(robot.bb.get("obs.proprio")["flange_pose_root"])
    z0 = float(F[2, 3])

    def height(r):
        r.bb.set("mon.dz", float(np.array(r.bb.get("obs.proprio")["flange_pose_root"])[2, 3]) - z0)

    robot.monitor_fn(height, every_ticks=1, budget_ms=5)
    robot.guard("too_low", when=lambda r: r.bb.get("mon.dz", 0.0) < guard_dz, response=lambda r: r.log("guard: too low"),
                scope="lowering", then="fail")
    ticket = robot.llm_start("gemini-2.5-flash-lite", "Say ok.")
    answer, fired, ticks = None, None, 0
    target = F.copy()
    target[2, 3] -= 0.15  # far past the guard's line: the guard must stop it
    with robot.scope("lowering"):
        h = robot.arm.go_to(target, frame="root")
        try:
            while ticks < 300 and not h.done:
                robot.tick()
                ticks += 1
                if answer is None:
                    r = robot.llm_poll(ticket)
                    if r is not None:
                        answer = r.get("text")
        except GuardFired as g:
            fired = g.name
    for _ in range(10):
        robot.tick()
        if answer is None:
            r = robot.llm_poll(ticket)
            answer = None if r is None else r.get("text")
    g = robot.gripper.move(0.04)
    for _ in range(60):
        robot.tick()
        if g.done:
            break
    events = [e["type"] for e in robot.events_log]
    return {"ok": True, "fired": fired, "arm": [h.status, h.reason], "dz": robot.bb.get("mon.dz"), "answer": answer,
            "gripper": [g.status, g.reason], "events": events, "ticks": ticks}
