"""The real gripper driver and the shared hand behaviour agree (embodiments/grippers/franka_hand_behavior.yaml): the
driver's constants are the file's, and it reports the file's results."""

import re
from pathlib import Path

from chefbot.embodiments.grippers import franka_hand as FH

DRIVER = Path(__file__).resolve().parents[2] / "onboard" / "drivers" / "gripper" / "gripper.cpp"


def test_the_drivers_constants_are_the_shared_ones():
    src = DRIVER.read_text()
    b = FH.behavior()
    held = float(re.search(r"GRIPPER_GRASP_MIN_WIDTH = ([0-9.]+)", src).group(1))
    tol = float(re.search(r"GRIPPER_REACHED_TOL = ([0-9.]+)", src).group(1))
    assert held == b["held_min_width_m"] and tol == b["reached_tol_m"]
    reported = set(re.findall(r'"(reached|stopped_short|held|empty|refused)"', src))
    assert reported == set(FH.RESULTS)


def test_results():
    assert FH.move_result(0.04, 0.0392) == "reached" and FH.move_result(0.0, 0.02) == "stopped_short"
    assert FH.grasp_result(0.0031) == "held" and FH.grasp_result(0.002) == "empty"
