"""The robot layer: ChefBot's robot software between an episode host and the hardware (layer.py), the command guard
(guard.py), the hardware interface (hardware.py), and the emulations of the robot's drivers a simulator runs under it
(opensai.py: the arm's joint controller; hb1.py: the base driver). docs/robot_layer.md.

Imported lazily: the driver emulations (opensai, hb1) need only numpy and ruckig, so a simulator's robot side without
the controller's dependencies (mink, coal) can import them."""

_NAMES = {"FLANGE_Z_MIN": "guard", "CommandGuard": "guard", "SafetyStop": "guard", "TICK_S": "layer", "RobotFault": "layer",
          "RobotLayer": "layer", "BASE_MODES": "layer"}  # fmt: skip


def __getattr__(name):
    if name in _NAMES:
        import importlib

        return getattr(importlib.import_module(f"chefbot.host.{_NAMES[name]}"), name)
    raise AttributeError(f"module 'chefbot.host' has no attribute {name!r}")
