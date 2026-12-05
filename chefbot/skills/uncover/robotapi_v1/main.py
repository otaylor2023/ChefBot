"""uncover (robot-api-v1): the agent's uncover tool, agent/tools/manip.py KitchenTools.uncover, on the session's RobotAPI."""


def run(ctx, id: str, wait: bool = True):
    return ctx.kitchen.uncover(id, wait)
