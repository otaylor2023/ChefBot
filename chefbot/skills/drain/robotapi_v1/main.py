"""drain (robot-api-v1): ABSTRACT. agent/tools/manip.py KitchenTools.drain on the session's RobotAPI."""


def run(ctx, id: str, into: str | None = None, wait: bool = True):
    return ctx.kitchen.drain(id, into, wait)
