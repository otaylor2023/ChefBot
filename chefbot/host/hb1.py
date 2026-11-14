"""The hb1 base driver as it runs on the robot, for a simulator's base: ChefBot's driver loop itself
(onboard/drivers/base/driver.py DriverLoop: command timeout, brake, max_vel_scale, nearest yaw, the planar limit along
the way to the goal) on a simulated Vehicle (base_controller.py's trajectory: Ruckig toward the goal at its velocity and
acceleration limits, from the measured pose every 4 ms), and the commands as the onboard server writes them
(onboard/robot_io.py base_target_odom, base_hold).

    base = BaseDriver(cap_vel=(0.25, 0.25, 0.8), cap_accel=(0.25, 0.25, 0.8))   # the robot's hard cap: launch.sh's driver args
    base.reset(pose, t)                     # the driver started with the base at `pose` (its odometry frame)
    base.target(pose, max_vel)              # robot_io.base_target_odom: a fresh goal (bumps hb1::cmd_seq)
    base.hold()                             # robot_io.base_hold: hb1::stop, brake and hold
    v = base.tick(t, x, dx)                 # every physics step: the base's commanded velocity (odometry frame) now

The store is the drivers' Redis keys (onboard/keys.py): a simulator behind the real onboard server (onboard/sim.py's
pattern) passes the same FakeRedis the server writes and calls only reset and tick.

Not modelled: the casters' steering (a caster flip slows the real base), wheel slip, the CAN bus.
"""

from __future__ import annotations

import numpy as np

from chefbot.onboard import keys as K

VEHICLE_PERIOD_S = 0.004  # the Vehicle's control loop (base_controller.py CONTROL_FREQ 250 Hz)
DRIVER_PERIOD_S = 0.01  # the driver loop's (driver.py main: sleep 0.01)
COMMAND_TIMEOUT_S = 0.3  # driver.py --command-timeout's default (launch.sh passes none)


class _Store:
    """get / set / incr on a dict (the drivers' Redis)."""

    def __init__(self):
        self.values: dict[str, str] = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = str(value)

    def incr(self, key):
        self.set(key, int(self.values.get(key, 0)) + 1)


class SimVehicle:
    """base_controller.Vehicle's trajectory, without its casters: what DriverLoop drives (x, dx, max_vel, max_accel,
    otg_inp, set_target_position, set_target_velocity)."""

    def __init__(self, max_vel, max_accel, period_s: float = VEHICLE_PERIOD_S):
        from ruckig import InputParameter, OutputParameter, Result, Ruckig

        self.max_vel, self.max_accel = np.array(max_vel, float), np.array(max_accel, float)
        self.otg = Ruckig(3, period_s)
        self.otg_inp, self.otg_out = InputParameter(3), OutputParameter(3)
        self.otg_inp.max_velocity = self.max_vel.tolist()
        self.otg_inp.max_acceleration = self.max_accel.tolist()
        self._working = Result.Working
        self.res = Result.Finished
        self.x, self.dx = np.zeros(3), np.zeros(3)
        self.v_cmd = np.zeros(3)

    def reset(self, x) -> None:
        from ruckig import ControlInterface, Result

        self.x, self.dx, self.v_cmd = np.array(x, float), np.zeros(3), np.zeros(3)
        self.otg_inp.control_interface = ControlInterface.Position
        self.otg_inp.current_position = self.x.tolist()
        self.otg_inp.current_velocity, self.otg_inp.current_acceleration = [0.0] * 3, [0.0] * 3
        self.otg_inp.target_position, self.otg_inp.target_velocity = self.x.tolist(), [0.0] * 3
        self.res = Result.Finished

    def set_target_position(self, position) -> None:
        from ruckig import ControlInterface

        self.otg_inp.control_interface = ControlInterface.Position
        self.otg_inp.target_position = [float(v) for v in position]
        self.otg_inp.target_velocity = [0.0] * 3
        self.res = self._working

    def set_target_velocity(self, velocity) -> None:
        from ruckig import ControlInterface

        self.otg_inp.control_interface = ControlInterface.Velocity
        self.otg_inp.target_velocity = np.clip(np.asarray(velocity, float), -self.max_vel, self.max_vel).tolist()
        self.res = self._working

    def step(self, x, dx) -> np.ndarray:
        """One control-loop tick from the measured pose and velocity: the commanded velocity (Vehicle.control_loop)."""
        self.x, self.dx = np.asarray(x, float).copy(), np.asarray(dx, float).copy()
        if self.res == self._working:
            self.otg_inp.current_position = self.x.tolist()
            self.res = self.otg.update(self.otg_inp, self.otg_out)
            self.otg_out.pass_to_input(self.otg_inp)
            self.v_cmd = np.array(self.otg_out.new_velocity)
        return self.v_cmd


class BaseDriver:
    def __init__(self, cap_vel, cap_accel, brake_accel=(0.25, 0.25, 0.8), command_timeout_s: float = COMMAND_TIMEOUT_S,
                 store=None, quiet: bool = True):  # fmt: skip
        """cap_vel, cap_accel: the driver's --max-vel-xy/--max-vel-yaw and --max-accel-* (launch.sh: the robot's cap,
        embodiments/<robot>/robot.yaml control.limits). quiet: the driver loop's lines ("no fresh command: braking")
        swallowed (a stepped simulator's; it redirects stdout while the loop runs, so not for a threaded caller)."""
        self.quiet = bool(quiet)
        self.cap_vel = (float(cap_vel[0]), float(cap_vel[2]))  # robot_io's base_max_vel: (xy, yaw)
        self.vehicle = SimVehicle((cap_vel[0], cap_vel[0], cap_vel[2]), (cap_accel[0], cap_accel[0], cap_accel[2]))
        self.brake_accel, self.timeout = tuple(brake_accel), float(command_timeout_s)
        self.r = store if store is not None else _Store()
        self._written: dict[str, str] = {}
        self.t = 0.0
        self.loop = None

    def reset(self, pose, t: float = 0.0) -> None:
        """The driver (re)started with the base still at `pose`: nothing fresh, holding there."""
        import contextlib
        import io

        from chefbot.onboard.drivers.base.driver import DriverLoop

        self.t = float(t)
        self.vehicle.reset(pose)
        self._written = {}
        with contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext():
            self.loop = DriverLoop(self.vehicle, self.r, self.timeout, clock=lambda: self.t, brake_accel=self.brake_accel)
        self._t_vehicle = self._t_driver = self.t

    # -- the commands, as the onboard server writes them (robot_io.py) -------------------------------------------

    def target(self, pose, max_vel) -> None:
        from chefbot.onboard.robot_io import base_scale

        self._set_on_change(K.BASE_MAX_VEL_SCALE, f"{base_scale(max_vel, self.cap_vel):.3f}")
        x, y, yaw = (float(v) for v in pose)
        self.r.set(K.BASE_DESIRED_POSE, f"[{x}, {y}, {yaw}]")
        self.r.incr(K.BASE_CMD_SEQ)
        self._written.pop(K.BASE_STOP, None)

    def hold(self) -> None:
        self._set_on_change(K.BASE_STOP, "stop")

    def _set_on_change(self, key: str, value: str) -> None:
        if self._written.get(key) != value:
            self.r.set(key, value)
            self._written[key] = value

    # -- time --------------------------------------------------------------------------------------------------

    def tick(self, t: float, x, dx) -> np.ndarray:
        """Advance to time t (any rate: the driver's loop and the Vehicle's run every period that has elapsed since
        the last call, in time order), the base measured at x, dx (odometry frame) at the last call. Returns the
        commanded base velocity averaged over the interval (each Vehicle command held until the next), so a caller
        that integrates it over its own step moves the base as the real one would."""
        import contextlib
        import io

        t = float(t)
        t_prev = self.t
        if t <= t_prev:
            return self.vehicle.v_cmd.copy()
        x, dx = np.asarray(x, float), np.asarray(dx, float)
        disp, cursor = np.zeros(3), t_prev
        while True:
            t_d, t_v = self._t_driver + DRIVER_PERIOD_S, self._t_vehicle + VEHICLE_PERIOD_S
            nxt = min(t_d, t_v)
            if nxt > t + 1e-9:
                break
            disp += self.vehicle.v_cmd * (nxt - cursor)
            cursor = self.t = nxt
            if t_d <= t_v:
                self._t_driver = t_d
                with contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext():  # its "braking" line
                    self.loop.step()
            else:
                self._t_vehicle = t_v
                # where the base is by now, from its measured pose and the velocity commanded since it was measured
                self.vehicle.step(x + self.vehicle.v_cmd * (nxt - t_prev), dx)
        disp += self.vehicle.v_cmd * (t - cursor)
        self.t = t
        return disp / (t - t_prev)

    @property
    def mode(self) -> str:
        return self.loop.mode if self.loop is not None else "idle"
