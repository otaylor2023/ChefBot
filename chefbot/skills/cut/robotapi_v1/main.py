"""cut (robot-api-v1): ABSTRACT. agent/tools/manip.py KitchenTools.cut on the session's RobotAPI."""


def run(ctx, id: str, style: str, wait: bool = True):
    return ctx.kitchen.cut(id, style, wait)
