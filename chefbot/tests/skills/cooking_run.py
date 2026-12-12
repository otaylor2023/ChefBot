"""Run a cooking skill's run() on the fake robot (tests and by hand): python -m chefbot.tests.skills.cooking_run pour/cup_v1"""

import importlib.util
import sys
from pathlib import Path

from chefbot.skills import ROOT
from chefbot.tests.skills.cooking_fake import FakeRobot


def load_skill(path):
    d = ROOT / path
    for m in ("main", "cookkit"):
        sys.modules.pop(m, None)
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("main", d / "main.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["main"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(d))


def run(path, robot=None, **args):
    import yaml

    robot = robot or FakeRobot()
    robot.arm_only = bool(yaml.safe_load((ROOT / path / "skill.yaml").read_text()).get("arm_only"))
    return load_skill(path).run(robot, **args), robot


if __name__ == "__main__":
    out, r = run(sys.argv[1], **dict(a.split("=", 1) for a in sys.argv[2:]))
    print("\n".join(r.logs[-25:]))
    print(out)
