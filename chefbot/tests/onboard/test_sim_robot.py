"""The stand-in robot (onboard/sim.py) runs the drivers' shared emulations (chefbot/host/hardware.py's promise): hb1's
driver loop at the robot's cap with its 0.3 s command timeout, and OpenSai's joint controller with the Franka driver's
limits, behind the real onboard server."""

import json
import math
import time

import numpy as np
import pytest

pytest.importorskip("ruckig")

from chefbot.host.hb1 import BaseDriver, COMMAND_TIMEOUT_S  # noqa: E402
from chefbot.onboard import keys as K  # noqa: E402
from chefbot.onboard.sim import FakeRedis, SimArm, SimBase, SimRobot  # noqa: E402

READY = [0.0, -1.34, 0.0, -2.01, 0.0, 1.62, 0.785]


def wait_until(cond, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_the_stand_in_base_is_the_hb1_driver_emulation():
    redis = FakeRedis()
    base = SimBase(redis, world_from_odom=(0.0, 0.0, 0.0))
    try:
        assert isinstance(base.driver, BaseDriver) and base.driver.timeout == COMMAND_TIMEOUT_S == 0.3
        assert base.driver.vehicle.max_accel.tolist() == [0.25, 0.25, 0.8]  # the robot's cap (no infinite acceleration)
        wait_until(lambda: int(redis.values.get(K.BASE_HEARTBEAT, 0)) > 3)  # the driver loop's heartbeat
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:  # fresh goals 1 m ahead for 1 s, as the onboard server writes them
            redis.set(K.BASE_DESIRED_POSE, "[1.0, 0.0, 0.0]")
            redis.incr(K.BASE_CMD_SEQ)
            time.sleep(0.05)
        x_then = base.odom[0]
        assert 0.1 < x_then < 0.25 + 0.01  # at most the 0.25 m/s cap, ramped up at 0.25 m/s^2
        time.sleep(1.5)  # no fresh goal: 0.3 s on (the timeout), then it brakes at 0.25 m/s^2 and stops
        assert base.odom[0] - x_then < 0.25 * 0.3 + 0.25**2 / (2 * 0.25) + 0.03
        x_stop = base.odom[0]
        time.sleep(0.3)
        assert abs(base.odom[0] - x_stop) < 1e-3
        pose = json.loads(redis.values[K.BASE_POSE])
        assert pose[0] == pytest.approx(base.odom[0], abs=0.01)  # the driver publishes its odometry
    finally:
        base.stop()


def test_the_stand_in_arm_is_opensais_joint_controller_with_the_franka_drivers_limits():
    redis = FakeRedis()
    arm = SimArm(redis, READY)
    try:
        goal = np.array(READY) + [0.3, 0, 0, 0, 0, 0, 0]
        redis.set(K.JOINT_GOAL_POSITION, json.dumps(goal.tolist()))
        redis.set(K.ACTIVE_CONTROLLER, K.JOINT_CONTROLLER)
        wait_until(lambda: abs(json.loads(redis.values[K.JOINT_POSITIONS])[0] - goal[0]) < 0.01)
        assert np.abs(arm.qd).max() <= 0.5 + 0.05  # OpenSai's OTG: 0.5 rad/s
        # a goal past joint 1's limit: the driver brakes it short (no reflex)
        far = goal.copy()
        far[0] = 2.9
        redis.set(K.JOINT_GOAL_POSITION, json.dumps(far.tolist()))
        time.sleep(6.5)
        from chefbot.host import franka as F

        assert F.HARD_MAX[0] - 0.05 < arm.q[0] < F.SF_POSITION_MAX[0] and arm.reflex is None
    finally:
        arm.stop()


def test_a_reflex_stops_the_stand_in_arms_driver_and_the_server_sees_it_frozen():
    from chefbot.environments.real.env import RealEnv

    q = list(READY)
    with SimRobot(arm_q=q, cameras=()) as sim:
        env = RealEnv(sim.url, np.eye(4))
        try:
            wait_until(lambda: env.raw_state().get("arm_live"))
            assert env.raw_state()["arm_frozen_s"] < 0.3
            sim.arm.q[3] = -3.06  # joint 4 past its limit (as a push would): Franka's reflex
            wait_until(lambda: sim.arm.reflex is not None)
            wait_until(lambda: env.raw_state()["arm_frozen_s"] > 0.5)  # the robot layer's "isn't publishing"
            assert "joint_position_limits_violation" in sim.arm.reflex
        finally:
            env.close()


def test_the_stand_in_robot_drives_its_base_through_the_server():
    from chefbot.environments.real.env import RealEnv
    from chefbot.interface.types import Pose2D

    with SimRobot(start=(1.0, 0.5, math.pi / 2), cameras=()) as sim:
        env = RealEnv(sim.url, np.eye(4), require_arm=False)
        try:
            wait_until(lambda: env.localization().live and env.raw_state().get("base_driver_live"))
            for _ in range(20):
                assert env.set_base_target(Pose2D(0.2, 0.0, 0.0), (0.25, 0.25, 0.8))
                time.sleep(0.05)
            wait_until(lambda: env.get_state().base_pose.x > 0.1)
            m = env.localization().mocap_pose
            assert m.y > 0.5 + 0.05  # odometry's x is the world's y here (yaw 90 deg)
        finally:
            env.close()
