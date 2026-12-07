"""crack (robot-api-v1): the agent's crack tool, agent/tools/manip.py KitchenTools.crack, on the session's RobotAPI."""


def run(ctx, id: str, wait: bool = True):
    return ctx.kitchen.crack(id, wait)
