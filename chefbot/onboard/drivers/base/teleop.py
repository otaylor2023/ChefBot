"""Drive the base by gamepad: gamepad_teleop.py (copied unchanged), full stick at a speed profile (default `teleop_fine`;
the gamepad's teleop_* may be over the robot's base cap, held to the gamepad's ceiling, interface/limits.py), and faster while either trigger is held (`teleop_boost`, over
the cap, held to the gamepad script's own Vehicle limits: interface/limits.py gamepad_boost; --no-boost: none).

    cd chefbot/onboard/drivers/base && ~/miniforge3/envs/zitibot/bin/python teleop.py [--profile teleop_fine] [--no-boost] [--one-axis] [--echo]

Run from this folder (gamepad_teleop imports base_controller, and it constants and utils, by name), with the repo on
PYTHONPATH (for chefbot.interface.limits). The gamepad: Start begins, Back stops, hold a bumper to drive (left: the
base's frame, right: the world's), the left stick moves, the right stick turns; full stick is the profile's speed, the
boost's while a trigger (LT or RT) is pressed firmly.

--one-axis: one motion at a time, for calibration drives (onboard/calibration/base.py): the left stick snaps to its
larger axis (pushed mostly up is exactly forward, the sideways part dropped), and the right stick turns only while the
left one is centred. With the left bumper the command is then purely forward, back, left, right or a turn in place.
--echo: the gamepad only (no Vehicle, no CAN: the base driver may run): prints the stick and the command it would
send, in m/s and rad/s, ten times a second, until Ctrl-C.
"""

import argparse
import math
import sys
import time

from chefbot.interface import limits

# gamepad_teleop.py's axes: 1 and 0 the left stick (forward, sideways), 3 the right stick (turn). The F710 in XInput
# mode (its switch on X, as the script's Start/Back buttons 7/6 assume): 2 and 5 the triggers, -1 released, +1 pressed.
FORWARD, SIDEWAYS, TURN = 1, 0, 3
TRIGGERS = (2, 5)
PRESSED = 0.5  # a trigger counts past this: SDL reads a trigger 0 (half) until its first press
CENTRED = 0.05  # the script's own deadzone


def boosted(joy) -> bool:
    """Either trigger pressed firmly."""
    n = joy.get_numaxes()
    return any(joy.get_axis(i) > PRESSED for i in TRIGGERS if i < n)


class Speeds:
    """The sticks scaled so full stick is the normal speed, or the boost's while a trigger is held: the Vehicle runs at
    the boost's limits, the stick asks for normal / boost of them."""

    def __init__(self, joy, normal, boost):
        self._joy = joy
        self._scale = {FORWARD: normal[0] / boost[0], SIDEWAYS: normal[1] / boost[1], TURN: normal[2] / boost[2]}

    def get_axis(self, i: int) -> float:
        v = self._joy.get_axis(i)
        return v if i not in self._scale or boosted(self._joy) else v * self._scale[i]

    def __getattr__(self, name):
        return getattr(self._joy, name)


def one_axis(forward: float, sideways: float, turn: float) -> tuple[float, float, float]:
    """The stick, reduced to one motion: the larger left-stick axis alone, else the turn alone."""
    if max(abs(forward), abs(sideways)) > CENTRED:
        return (forward, 0.0, 0.0) if abs(forward) >= abs(sideways) else (0.0, sideways, 0.0)
    return 0.0, 0.0, turn


class OneAxisJoystick:
    """The gamepad, read through one_axis; buttons and everything else as they are."""

    def __init__(self, joy):
        self._joy = joy

    def get_axis(self, i: int) -> float:
        f, s, t = one_axis(self._joy.get_axis(FORWARD), self._joy.get_axis(SIDEWAYS), self._joy.get_axis(TURN))
        return {FORWARD: f, SIDEWAYS: s, TURN: t}.get(i, self._joy.get_axis(i))

    def __getattr__(self, name):
        return getattr(self._joy, name)


def command(f: float, s: float, t: float, vel: float, yaw_vel: float, snap: bool) -> tuple[float, float, float]:
    """What gamepad_teleop would send for these raw axes (its signs, deadzone and scaling), in m/s, m/s, rad/s."""
    if snap:
        f, s, t = one_axis(f, s, t)

    def dz(v):
        return 0.0 if abs(v) <= CENTRED else math.copysign((abs(v) - CENTRED) / (1 - CENTRED), v)

    return -dz(f) * vel, -dz(s) * vel, -dz(t) * yaw_vel  # x forward, y left, yaw left (CCW) positive


def echo(vel: float, yaw_vel: float, snap: bool, boost=None) -> None:
    import pygame

    pygame.init()
    joy = pygame.joystick.Joystick(0)
    print(f"gamepad: {joy.get_name()} ({joy.get_numaxes()} axes); no base. Ctrl-C stops.", flush=True)
    names = {True: "base frame (left bumper)", False: "global (right bumper)"}
    try:
        while True:
            pygame.event.pump()
            f, s, t = joy.get_axis(FORWARD), joy.get_axis(SIDEWAYS), joy.get_axis(TURN)
            fast = boost is not None and boosted(joy)
            vx, vy, w = command(f, s, t, boost[0] if fast else vel, boost[2] if fast else yaw_vel, snap)
            held = joy.get_button(4) or joy.get_button(5)
            frame = names[bool(joy.get_button(4))] if held else "no bumper: base would not move"
            moves = [n for n, v in (("forward" if vx > 0 else "back", vx), ("left" if vy > 0 else "right", vy),
                                    ("turn left" if w > 0 else "turn right", w)) if v]  # fmt: skip
            print(f"raw stick fwd {-f:+.2f} side {-s:+.2f} turn {-t:+.2f}  ->  vx {vx:+.3f} vy {vy:+.3f} m/s  "
                  f"yaw {w:+.3f} rad/s  [{', '.join(moves) or 'still'}]  {frame}{'  BOOST' if fast else ''}", flush=True)  # fmt: skip
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="teleop_fine", help="full stick's speed profile (embodiments/speed_profiles.yaml)")
    ap.add_argument("--no-boost", action="store_true", help="no faster speed on the triggers")
    ap.add_argument("--embodiment", default="tidybot_fr3")
    ap.add_argument("--one-axis", action="store_true", help="one motion at a time (forward/back, left/right, or a turn)")
    ap.add_argument("--echo", action="store_true", help="print the stick and the command only; no base")
    a = ap.parse_args()
    try:
        # a gamepad profile (teleop_*) may be over the cap, held to the gamepad's ceiling; any other, under the cap
        vel, accel = limits.gamepad_profile(a.profile) if a.profile.startswith("teleop") else limits.base_profile(a.profile, a.embodiment)
        boost, boost_accel = (None, None) if a.no_boost else limits.gamepad_boost()
    except ValueError as e:
        sys.exit(f"[gamepad] {e}")
    if boost is not None and any(b < v for b, v in zip(boost, vel)):
        boost, boost_accel = None, None  # a profile as fast as the boost: nothing to boost to
    if a.echo:
        echo(vel[0], vel[2], a.one_axis, boost)
        return
    import gamepad_teleop as teleop

    class Held(teleop.Vehicle):  # the script builds Vehicle(max_vel=(1.0, 1.0, 3.14), ...) on Start: the profile's instead
        def __init__(self, *args, **kwargs):
            kwargs.update(max_vel=vel if boost is None else boost)
            if (accel if boost is None else boost_accel) is not None:
                kwargs.update(max_accel=accel if boost is None else boost_accel)
            super().__init__(*args, **kwargs)

    teleop.Vehicle = Held
    print(f"[gamepad] profile {a.profile}: at most {vel[0]} m/s, {vel[2]} rad/s (accel {accel}); Start begins, hold a bumper to drive", flush=True)
    if boost is not None:
        print(f"[gamepad] hold a trigger for {boost[0]} m/s, {boost[2]} rad/s (accel {boost_accel}): over the robot's cap, by hand only", flush=True)
    t = teleop.GamepadTeleop()
    if a.one_axis:
        t.joy = OneAxisJoystick(t.joy)
        print("[gamepad] one axis at a time: forward/back, left/right, or turn", flush=True)
    if boost is not None:
        t.joy = Speeds(t.joy, vel, boost)
    try:
        t.run()
    finally:
        if t.vehicle:
            t.vehicle.stop_control()


if __name__ == "__main__":
    main()
