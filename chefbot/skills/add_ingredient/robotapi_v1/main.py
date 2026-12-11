"""add_ingredient (robot-api-v1): ABSTRACT. agent/tools/manip.py KitchenTools.add_ingredient on the session's RobotAPI."""


def run(ctx, item: str, amount: float, unit: str, into: str, wait: bool = True):
    return ctx.kitchen.add_ingredient(item, amount, unit, into, wait)
