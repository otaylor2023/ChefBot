"""The Franka Hand's command behaviour (franka_hand_behavior.yaml, next to this file): the one definition the real
driver (onboard/drivers/gripper/gripper.cpp) and the sims' hands (agentic-skills-exploration robots/fr3/hand.py) share.

    B = behavior()                      the numbers
    move_result(target_m, width_m)      "reached" | "stopped_short"
    grasp_result(width_m)               "held" | "empty"
"""

from __future__ import annotations

import functools
from pathlib import Path

import yaml

FILE = Path(__file__).with_name("franka_hand_behavior.yaml")
RESULTS = ("reached", "stopped_short", "held", "empty", "refused")


@functools.lru_cache(maxsize=1)
def behavior() -> dict:
    b = yaml.safe_load(FILE.read_text())
    assert tuple(b["results"]) == RESULTS, b["results"]
    return b


def move_result(target_m: float, width_m: float) -> str:
    return "reached" if abs(float(width_m) - float(target_m)) <= behavior()["reached_tol_m"] else "stopped_short"


def grasp_result(width_m: float) -> str:
    return "held" if float(width_m) > behavior()["held_min_width_m"] else "empty"
