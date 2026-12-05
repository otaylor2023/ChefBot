"""cover (robot-api-v1): the agent's cover tool, agent/tools/manip.py KitchenTools.cover, on the session's RobotAPI."""


def run(ctx, id: str, lid: str | None = None, wait: bool = True):
    return ctx.kitchen.cover(id, lid, wait)
