"""FixtureActuator: open and close fixtures (doors, drawers), turn appliances on and off, cover and uncover pots.

Scripted in sim for v0.1; a real implementation (arm on the handle) keeps the
same interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from chefbot.interface.types import ActuationResult, Detection

OPEN = "open"
CLOSED = "closed"
ON = "on"
OFF = "off"
UNKNOWN = "unknown"
COVERED = "covered"
UNCOVERED = "uncovered"


class FixtureActuator(ABC):
    @abstractmethod
    def set_state(self, fixture: Detection, open: bool) -> ActuationResult:
        """Open or close the fixture `fixture` refers to (the fixture itself or
        one of its handles). `success=False` if it is not something that opens."""

    @abstractmethod
    def get_state(self, fixture: Detection) -> str:
        """OPEN | CLOSED | UNKNOWN (also for things that do not open)."""

    def get_power(self, appliance: Detection) -> str:
        """ON | OFF | UNKNOWN (also for things that do not turn on): burners, appliances."""
        return UNKNOWN

    def set_power(self, appliance: Detection, on: bool) -> ActuationResult:
        """Turn a burner (its knob) or an appliance on or off."""
        return ActuationResult(False, True, f"the {appliance.label} cannot be turned on or off here")

    def get_cover(self, target: Detection) -> str:
        """COVERED | UNCOVERED for a pot or pan, UNKNOWN for anything else (or with no lid model)."""
        return UNKNOWN

    def set_cover(self, target: Detection, covered: bool, lid: Detection | None = None) -> ActuationResult:
        """Put a lid on `target` (`lid`, or the nearest free lid) or take its lid off and set it aside."""
        return ActuationResult(False, True, f"the {target.label} cannot be covered here")

    def swept_xy(self, fixture: Detection, open: bool) -> np.ndarray | None:
        """World xy points (N, 2) the fixture passes through on its way to the
        requested state (a door's arc). The robot keeps its base out of them
        while the fixture moves. None: nothing sweeps the floor."""
        return None
