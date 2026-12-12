"""The base's hard speed cap and the speed profiles under it: one copy, read as data by the laptop (embodiments' Robot.speed)
and the robot computer (the onboard server, launch.sh's base driver, the gamepad).

The cap is the embodiment's robot.yaml `control.limits`: base_max_vel [x, y, yaw] (m/s, m/s, rad/s) and base_max_accel
(m/s^2, m/s^2, rad/s^2). The driver runs at it; nothing that moves the base may ask for more: a profile whose base
speed is over it is refused, not clipped (a run asking for more than the robot allows is a mistake to say, not to
paper over).

The profiles are embodiments/speed_profiles.yaml. A profile may set the arm's rates, the base's, or both; a run picks one
for the arm and one for the base (run_real --arm-speed / --base-speed; --speed both). `teleop` is the gamepad's (the
base's only). `max` is not in the file: the base at the embodiment's cap (whatever it is now), and the arm's joints at
what the arm's own joint controller allows (its OTG's slowest joint, onboard/bringup/chefbot_fr3.xml: 0.5 rad/s), the
flange's rates `fast`'s (the joints bind first).

    cap = base_cap("tidybot_fr3")                     # {"vel": (vx, vy, vyaw), "accel": (ax, ay, ayaw)}
    vel, accel = base_profile("teleop", "tidybot_fr3")  # refused (ValueError) if over the cap
"""

from __future__ import annotations

from pathlib import Path

import yaml

EMBODIMENTS = Path(__file__).resolve().parent.parent / "embodiments"
PROFILES = EMBODIMENTS / "speed_profiles.yaml"
BASE_KEYS = ("base_max_vel",)
ARM_KEYS = ("arm_lin", "arm_ang", "joint")
DRIVER_CEILING = (0.5, 0.5, 1.0)  # the base driver refuses to run faster (onboard/drivers/base/driver.py)
GAMEPAD_CEILING = (1.0, 1.0, 3.14)  # gamepad_teleop.py's own Vehicle (it runs the base itself, the driver stopped)
BOOST = "teleop_boost"  # the gamepad's boost, over the cap: gamepad_boost only
MAX, ARM_MAX = "max", "fast"  # `max`: the base at its cap, the arm's flange at ARM_MAX's rates, its joints at the OTG's
OPENSAI_CONFIG = Path(__file__).resolve().parent.parent / "onboard" / "bringup" / "chefbot_fr3.xml"


def arm_joint_cap(path: Path = OPENSAI_CONFIG) -> float:
    """The arm's joint controller's speed limit (rad/s): its OTG's slowest joint (chefbot_fr3.xml joint_controller)."""
    import re

    text = Path(path).read_text()  # OpenSai's config: not one XML document (several top-level elements), so by pattern
    block = re.search(r'<controller name="joint_controller">(.*?)</controller>', text, re.S)
    m = re.search(r'<otg[^>]*maxVelocity="([^"]+)"', block.group(1)) if block else None
    if m is None:
        raise ValueError(f"no joint_controller OTG maxVelocity in {path}")
    return min(float(v) for v in m.group(1).split())


def profiles() -> dict:
    return yaml.safe_load(PROFILES.read_text())


def profile(name: str) -> dict:
    ps = profiles()
    if name not in ps:
        raise ValueError(f"no speed profile {name!r}; profiles: {', '.join(ps)}, {MAX}")
    return ps[name]


def base_cap(embodiment: str = "tidybot_fr3") -> dict:
    """The embodiment's hard base cap: {"vel": (x, y, yaw), "accel": (x, y, yaw) or None}."""
    raw = yaml.safe_load((EMBODIMENTS / embodiment / "robot.yaml").read_text())
    lim = (raw.get("control") or {}).get("limits") or {}
    if "base_max_vel" not in lim:
        raise ValueError(f"embodiment {embodiment!r} has no control.limits.base_max_vel (its base's hard cap)")
    accel = lim.get("base_max_accel")
    return {"vel": tuple(float(v) for v in lim["base_max_vel"]), "accel": None if accel is None else tuple(float(v) for v in accel)}


def base_stop(embodiment: str = "tidybot_fr3") -> dict:
    """The base's measured stop (control.limits base_stop_tau_s, base_stop_brake_mps2), {} if the embodiment has none
    (navigation then refuses to size its speed by it: robot/nav/speed.py StopModel.from_limits)."""
    raw = yaml.safe_load((EMBODIMENTS / embodiment / "robot.yaml").read_text())
    lim = (raw.get("control") or {}).get("limits") or {}
    return {k: float(lim[k]) for k in ("base_stop_tau_s", "base_stop_brake_mps2") if k in lim}


def base_profile(name: str, embodiment: str = "tidybot_fr3") -> tuple[tuple, tuple | None]:
    """A profile's base velocity and acceleration (the cap's acceleration if the profile sets none), refused if either is
    over the embodiment's cap or the profile has no base speed."""
    cap = base_cap(embodiment)
    if name == MAX:
        return cap["vel"], cap["accel"]
    p = profile(name)
    if "base_max_vel" not in p:
        raise ValueError(f"speed profile {name!r} has no base speed (base_max_vel)")
    vel = tuple(float(v) for v in p["base_max_vel"])
    accel = tuple(float(v) for v in p["base_max_accel"]) if "base_max_accel" in p else cap["accel"]
    over = [f"{what} {mine} > {limit}" for what, mine, limit in (("velocity", vel, cap["vel"]), ("acceleration", accel, cap["accel"]))
            if mine is not None and limit is not None and any(a > b + 1e-9 for a, b in zip(mine, limit))]  # fmt: skip
    if over:
        raise ValueError(f"speed profile {name!r} is over {embodiment}'s base cap ({'; '.join(over)}): pick a slower one")
    return vel, accel


def gamepad_profile(name: str) -> tuple[tuple, tuple | None]:
    """A gamepad speed profile (teleop_*: velocity, acceleration): may be over the robot's cap, for driving by hand only,
    and held to the gamepad script's own Vehicle limits (GAMEPAD_CEILING) instead. base_profile refuses those over the cap, so
    nothing else can ask for them."""
    if not name.startswith("teleop"):
        raise ValueError(f"speed profile {name!r} is not a gamepad one (teleop_*): use base_profile")
    p = profile(name)
    vel = tuple(float(v) for v in p["base_max_vel"])
    accel = tuple(float(v) for v in p["base_max_accel"]) if "base_max_accel" in p else None
    if any(v > c + 1e-9 for v, c in zip(vel, GAMEPAD_CEILING)):
        raise ValueError(f"speed profile {name!r} {vel} is over the gamepad's ceiling {GAMEPAD_CEILING}")
    return vel, accel


def gamepad_boost() -> tuple[tuple, tuple | None]:
    """The gamepad's boost (velocity, acceleration): gamepad_profile(BOOST)."""
    return gamepad_profile(BOOST)


# The base on wheel odometry alone (no mocap: run_real --base-mode odometry, the houses' sims): no faster than this profile's
# base speed (normal: 0.2 m/s, 0.375 rad/s asked; the driver's one scale of the cap makes that 0.117 m/s, 0.375 rad/s).
# Conservative: nothing outside the driver's own stops can halt the base there (docs/robot_layer.md). Change it here.
ODOMETRY_BASE_PROFILE = "normal"


def odometry_base_check(vel) -> None:
    """Refuse (ValueError) a base speed over ODOMETRY_BASE_PROFILE's: the odometry-only base mode's cap."""
    cap = tuple(float(v) for v in profile(ODOMETRY_BASE_PROFILE)["base_max_vel"])
    if any(float(v) > c + 1e-9 for v, c in zip(vel, cap)):
        raise ValueError(f"base speed {tuple(vel)} is over the odometry-only mode's cap {cap} (profile {ODOMETRY_BASE_PROFILE!r}): "
                         "pick a slower base profile")


def arm_profile(name: str) -> tuple[float, float, float]:
    """A profile's arm rates (arm_lin m/s, arm_ang rad/s, joint rad/s), refused if it has none."""
    p = profile(ARM_MAX if name == MAX else name)
    missing = [k for k in ARM_KEYS if k not in p]
    if missing:
        raise ValueError(f"speed profile {name!r} has no arm rates ({', '.join(missing)}): it is for the base only")
    joint = arm_joint_cap() if name == MAX else float(p["joint"])
    return float(p["arm_lin"]), float(p["arm_ang"]), joint
