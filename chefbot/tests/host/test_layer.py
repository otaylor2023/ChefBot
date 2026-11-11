"""The robot layer (chefbot/host): the drivers' emulations a simulator runs (OpenSai's joint controller, the hb1 base
driver), the layer's faults and gripper commands, and the controller's base targets."""

import numpy as np
import pytest

from chefbot import embodiments
from chefbot.host import RobotFault, RobotLayer, SafetyStop
from chefbot.host.hb1 import BaseDriver
from chefbot.interface.types import EnvState, Pose2D

pytest.importorskip("ruckig")


# -- OpenSai's joint controller ---------------------------------------------------------------------------------------


def test_the_joint_controllers_config_is_the_arms_speed_cap():
    from chefbot.host.opensai import joint_controller_config
    from chefbot.interface.limits import arm_joint_cap

    c = joint_controller_config()
    assert c["otg"] == "jerk" and c["kp"].tolist() == [300, 300, 300, 300, 120, 80, 30]
    assert c["kv"].tolist() == [25, 25, 25, 25, 12, 10, 5]
    assert c["max_velocity"].min() == arm_joint_cap() == 0.5


def test_the_otg_moves_no_faster_than_its_limits_and_arrives():
    from chefbot.host.opensai import JointController

    jc = JointController(0.002)
    jc.reset(np.zeros(7))
    jc.set_goal(np.full(7, 1.0))
    vmax, amax = 0.0, 0.0
    prev = np.zeros(7)
    for _ in range(3000):  # 6 s
        q, qd = jc.update()
        vmax, amax = max(vmax, np.abs(qd).max()), max(amax, np.abs(qd - prev).max() / 0.002)
        prev = qd
    assert np.allclose(q, 1.0, atol=1e-6)
    assert vmax <= 0.6 + 1e-6 and np.abs(jc.qd_d).max() < 1e-9
    assert amax <= 1.5 + 1e-3
    tau = jc.torque(q - 0.01, np.zeros(7))
    assert np.allclose(tau, 0.01 * jc.kp)


# -- the hb1 base driver ----------------------------------------------------------------------------------------------


def _drive(driver, seconds, every_s=0.05, goal=(0.5, 0.0, 0.0), max_vel=(0.2, 0.2, 0.375), until_s=None, hold_every=None):
    x, dx, t, h = np.zeros(3), np.zeros(3), 0.0, 0.002
    driver.reset(x, 0.0)
    vmax = 0.0
    for k in range(int(seconds / h)):
        t += h
        if (until_s is None or t <= until_s) and k % int(every_s / h) == 0:
            driver.target(goal, max_vel)
        if hold_every and k % int(hold_every / h) == int(hold_every / h) - 1:
            driver.hold()
        dx = driver.tick(t, x, dx)
        x = x + dx * h
        vmax = max(vmax, float(np.hypot(*dx[:2])))
    return x, vmax


def test_the_base_driver_goes_at_one_scale_of_its_cap():
    x, vmax = _drive(BaseDriver((0.25, 0.25, 0.8), (0.25, 0.25, 0.8)), 6.0)
    assert np.allclose(x, [0.5, 0, 0], atol=1e-3)
    # normal's 0.2 m/s and 0.375 rad/s: one scale, the tighter (0.375 / 0.8), of the 0.25 m/s cap
    assert vmax == pytest.approx(0.25 * 0.375 / 0.8, abs=2e-3)


def test_the_base_driver_brakes_without_fresh_goals():
    x, _ = _drive(BaseDriver((0.25, 0.25, 0.8), (0.25, 0.25, 0.8)), 6.0, until_s=1.5)
    assert 0.1 < x[0] < 0.3  # it stopped short: the goal expired 0.3 s after the last one


def test_a_hold_every_step_would_have_kept_the_base_braking():
    x, _ = _drive(BaseDriver((0.25, 0.25, 0.8), (0.25, 0.25, 0.8)), 5.0, hold_every=1 / 15)
    assert x[0] < 0.05  # hb1::stop brakes to rest before the next goal counts (the controller no longer sends it)


# -- the layer --------------------------------------------------------------------------------------------------------

READY = np.array([0.0, -0.75, 0.0, -2.16, 0.0, 1.41, 0.785])


class Hardware:
    """Joints at their targets at once, a base that takes targets, simulated time."""

    def __init__(self):
        self.t, self.q, self.width = 0.0, READY.copy(), 0.08
        self.sent: list = []

    def get_state(self):
        return EnvState(Pose2D(0.0, 0.0, 0.0), np.zeros(3), False, self.t, self.q.copy(), np.zeros(7), self.width, False)

    def set_arm_joint_targets(self, q):
        self.sent.append(("arm", np.asarray(q, float).copy()))
        self.q = np.asarray(q, float).copy()

    def set_base_target(self, pose, max_vel):
        self.sent.append(("base_target", pose))
        return True

    def set_base_velocity(self, *v, **k):
        self.sent.append(("base_velocity", v))

    def set_gripper(self, closed):
        self.sent.append(("gripper", closed))

    def gripper_move(self, width, speed):
        self.sent.append(("move", width, speed))

    def gripper_grasp(self, speed, force):
        self.sent.append(("grasp", speed, force))

    def wait_for_next_tick(self, dt):
        self.t += dt


@pytest.fixture
def robot():
    return embodiments.load("tidybot_fr3")


def test_a_pose_target_base_is_not_stopped_at_each_step(robot):
    hw = Hardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"), base=True)
    layer.reset()
    row = layer.hold_row()
    for _ in range(5):
        layer.control_step(row)
    assert any(s[0] == "base_target" for s in hw.sent) and not any(s[0] == "base_velocity" for s in hw.sent)


def test_a_refused_command_halts_the_robot_until_reset(robot):
    hw = Hardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"), base=True, log=lambda *a: None)
    layer.reset()
    bad = READY.copy()
    bad[0] = 1.8  # joint 1 swung round: the arm through the pole (8 cm into its keep-out)
    for _ in range(200):  # toward it at the profile's joint rate (no IK in "joints" steps): refused at the keep-out
        try:
            layer.control_step([*bad, 0.0], "joints")
        except RobotFault as e:
            assert "robot halted: the arm would go into the keep-out of the pole" in str(e) and isinstance(layer.fault, SafetyStop)
            break
    else:
        pytest.fail("never refused")
    assert hw.sent[-1][0] == "base_velocity"  # the hold: the arm at its joints, the base told to hold
    assert hw.sent[-2][0] == "arm" and np.allclose(hw.sent[-2][1], hw.q)
    n = len(hw.sent)
    with pytest.raises(RobotFault):
        layer.control_step(layer.hold_row())
    assert len(hw.sent) == n  # nothing more sent
    t = hw.t
    layer.idle_step()
    assert hw.t > t and len(hw.sent) == n
    layer.gripper_move(0.5, 1.0)  # the gripper still works, clamped as its driver clamps
    assert hw.sent[-1] == ("move", 0.08, 0.1)
    layer.reset()
    layer.control_step(layer.hold_row())


def test_gripper_commands_are_clamped_and_said_in_proprio(robot):
    hw = Hardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"))
    layer.reset()
    assert layer.proprio(0)["gripper_command"] is None
    layer.gripper_grasp(0.001, 100.0)
    p = layer.proprio(3)
    assert hw.sent[-1] == ("grasp", 0.01, 70.0) and p["gripper_command"] == {"kind": "grasp", "speed_mps": 0.01, "force_n": 70.0}
    assert p["gripper_closed_cmd"] and p["step"] == 3 and p["sim_time_s"] == pytest.approx(0.2)
    layer.control_step(layer.hold_row())  # the row says closed: nothing new is sent
    assert not any(s[0] == "gripper" for s in hw.sent[:-1]) or hw.sent.count(("gripper", True)) <= 1


def _to_02(hz):
    driver = BaseDriver((0.25, 0.25, 0.8), (0.25, 0.25, 0.8))
    x, dx, h = np.zeros(3), np.zeros(3), 1.0 / hz
    driver.reset(x, 0.0)
    reached, peak = None, 0.0
    for k in range(int(6.0 / h)):
        t = (k + 1) * h
        if k % max(1, int(round(0.05 / h))) == 0:
            driver.target((0.2, 0.0, 0.0), (0.25, 0.25, 0.8))
        dx = driver.tick(t, x, dx)
        x = x + dx * h
        peak = max(peak, x[0])
        if reached is None and x[0] > 0.195:
            reached = t
    return x[0], peak, reached


def test_the_base_driver_is_the_same_at_any_caller_rate():
    """The driver's and the Vehicle's loops run by elapsed time: a 120 Hz caller (the realsim's physics) drives the
    base as fast and stops it as close as a 500 Hz one (stepping the Vehicle once per call ran it at half speed and
    overshot 0.2 m by 7 cm)."""
    ref = _to_02(500)
    for hz in (250, 120, 60):
        x, peak, reached = _to_02(hz)
        assert x == pytest.approx(0.2, abs=0.003) and peak < 0.205
        assert reached == pytest.approx(ref[2], abs=0.05)


# -- base modes -------------------------------------------------------------------------------------------------------


class NoMocap(Hardware):
    """A robot whose mocap reports no pose (a house: RealEnv's reading when mocap isn't live)."""

    def get_state(self):
        from dataclasses import replace

        from chefbot.interface.types import LocalizationReading

        return replace(super().get_state(), localization=LocalizationReading(None, float("inf")))


def _base_row(layer, dx):
    row = layer.hold_row()
    row[8] += dx
    return row


def test_without_mocap_the_mocap_mode_stops_and_the_odometry_mode_drives(robot):
    from chefbot.robot.safety import BaseStopped

    layer = RobotLayer(NoMocap(), robot, robot.speed("normal"), base="mocap", log=lambda *a: None)
    layer.reset()
    with pytest.raises(RobotFault, match="no localization"):
        layer.control_step(_base_row(layer, 0.1))
    assert isinstance(layer.fault, BaseStopped)
    hw = NoMocap()
    layer = RobotLayer(hw, robot, robot.speed("normal"), base="odometry")
    layer.reset()
    for _ in range(5):
        layer.control_step(_base_row(layer, 0.1))
    assert any(s[0] == "base_target" for s in hw.sent) and layer.fault is None


def test_the_odometry_mode_is_capped_and_takes_no_map(robot, tmp_path):
    with pytest.raises(ValueError, match="odometry-only mode's cap"):
        RobotLayer(NoMocap(), robot, robot.speed("normal", base="teleop"), base="odometry")
    with pytest.raises(ValueError, match="takes no map"):
        RobotLayer(NoMocap(), robot, robot.speed("slow"), base="odometry", base_map=tmp_path)
    assert RobotLayer(NoMocap(), robot, robot.speed("slow"), base=False).base_mode == "hold"
    assert RobotLayer(NoMocap(), robot, robot.speed("slow"), base=True).base_mode == "mocap"


def test_the_sims_start_at_the_ready_position_clear_of_the_keep_out(robot):
    from chefbot.host.guard import CommandGuard
    from chefbot.interface.workspace import READY as Q_READY

    assert tuple(robot.raw["start_q"]) == tuple(Q_READY)
    g = CommandGuard(None, robot)
    assert g.violation(robot.raw["start_q"]) is None and g.clearance(robot.raw["start_q"]) > 0.02


# -- the arm's own links ----------------------------------------------------------------------------------------------

FOLD = np.array([0.155, -1.403, -0.458, -2.982, -2.005, 2.863, -0.667])  # 2026-11-10's fold, replayed: link6 4 cm from link2


def test_ready_and_the_labs_poses_are_clear_of_the_arms_own_links(robot):
    from chefbot.embodiments.self_collision import KEEP_M
    from chefbot.host.guard import CommandGuard
    from chefbot.interface.workspace import HAND_DOWN, READY as Q

    g = CommandGuard(None, robot)
    for q in (Q, HAND_DOWN, [0.8296, -0.6723, -0.3263, -2.3779, 1.0866, 3.7374, 2.678], [0.8707, -0.5773, -0.467, -2.3534, 0.8575, 3.79, 2.8905]):
        assert g.self_distance(q)[0] > KEEP_M
        g.check(q)
    assert g.self_distance(FOLD)[0] < 0.045


def test_a_joints_command_folding_the_arm_into_itself_halts_it(robot):
    hw = Hardware()
    hw.q = np.array([0.0, -1.34, 0.0, -2.01, 0.0, 1.62, 0.785])
    layer = RobotLayer(hw, robot, robot.speed("normal"), log=lambda *a: None)
    layer.reset()
    with pytest.raises(RobotFault, match=r"robot halted: arm self-collision \(link\d, link\d d=0\.0\d\d m\)"):
        for _ in range(300):
            layer.control_step([*FOLD, 0.0], "joints")


def test_the_controller_keeps_the_arm_off_itself_on_the_folding_target(robot):
    """The pregrasp that folded the real arm (flange low and close in front of the arm, the hand pointing ahead): the
    controller now stops short of it, its links KEEP_M apart, the elbow off its limit."""
    import mujoco

    from chefbot.embodiments.self_collision import KEEP_M, SelfCollision

    hw = Hardware()
    hw.q = np.array([0.0, -1.34, 0.0, -2.01, 0.0, 1.62, 0.785])
    layer = RobotLayer(hw, robot, robot.speed("normal"), log=lambda *a: None)
    layer.reset()
    F = robot.kin.flange_pose(FOLD)
    from chefbot.embodiments.wholebody import quat_wxyz

    row = [*F[:3, 3], *quat_wxyz(F[:3, :3]), 0.0]
    m = robot.kin.ik.model
    d, sc = mujoco.MjData(m), SelfCollision(m)
    least = 1.0
    for _ in range(150):
        layer.control_step(row, "arm")
        d.qpos[:7] = hw.q
        mujoco.mj_kinematics(m, d)
        least = min(least, sc.closest(d)[0])
    assert least > KEEP_M - 0.005 and layer.fault is None
    assert hw.q[3] > -2.9  # the elbow not folded to its limit (-2.98)


def test_a_rows_unchanged_gripper_column_never_undoes_an_explicit_gripper_command(robot):
    """The real host re-applies its last row every tick: a column that stays as it was must leave an explicit
    gripper_move / gripper_grasp alone; a column that changes and disagrees still opens or closes the hand."""
    hw = Hardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"))
    layer.reset()
    closed = layer.hold_row()
    closed[7] = 1.0
    layer.control_step(closed)  # the row closes the hand (its first column: sent)
    assert hw.sent.count(("gripper", True)) == 1
    layer.gripper_move(0.025, 0.05)  # an explicit partial move
    for _ in range(5):
        layer.control_step(closed)  # the same closed row, re-applied every tick
    assert hw.sent.count(("gripper", True)) == 1 and hw.sent[-1][0] != "gripper"  # the move stands
    opened = list(closed)
    opened[7] = 0.0
    layer.control_step(opened)  # the column changes to open and disagrees with the move? (a move is "open"): no
    assert ("gripper", False) not in hw.sent
    layer.gripper_grasp(0.05, 40.0)  # an explicit grasp at 40 N
    for _ in range(3):
        layer.control_step(opened)  # the open row, unchanged: the grasp stands
    assert ("gripper", False) not in hw.sent
    layer.control_step(closed)  # the column changes to closed, agreeing with the grasp: nothing re-sent at 20 N
    assert hw.sent.count(("gripper", True)) == 1
    layer.control_step(opened)  # the column changes to open, disagreeing with the grasp: the hand opens
    assert hw.sent[-1] == ("gripper", False) or ("gripper", False) in hw.sent[-3:]


class HoldingHardware(Hardware):
    """Hardware whose gripper driver reports its last command (the robot: the driver's Redis keys), as a gripper
    holding something between runs does."""

    def __init__(self, last=None):
        super().__init__()
        self.last = last

    def gripper_last_command(self):
        return self.last

    def gripper_grasp(self, speed, force):
        super().gripper_grasp(speed, force)
        self.last = {"kind": "grasp", "speed_mps": speed, "force_n": force}

    def gripper_move(self, width, speed):
        super().gripper_move(width, speed)
        self.last = {"kind": "move", "width_m": width, "speed_mps": speed}

    def set_gripper(self, closed):
        super().set_gripper(closed)
        self.last = {"kind": "grasp", "speed_mps": 0.05, "force_n": 20.0} if closed else {"kind": "move", "width_m": 0.08, "speed_mps": 0.05}


def test_a_new_run_starts_from_the_grippers_actual_state_and_sends_nothing(robot):
    """2026-11-10: a new run's first row re-sent "open" and dropped what the hand held. A run (and an agent's next
    skill: the same reset) now starts from the command the hardware reports: nothing is re-sent unless it changes."""
    hw = HoldingHardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"))
    layer.reset()
    layer.gripper_grasp(0.05, 40.0)  # run 1 grasps something at 40 N
    layer.control_step(layer.hold_row())
    sent = list(hw.sent)
    for _ in range(2):  # run 2, then run 3 (each its own reset; the hand holding all along)
        layer.reset()
        p = layer.proprio(0)
        assert p["gripper_command"] == {"kind": "grasp", "speed_mps": 0.05, "force_n": 40.0} and p["gripper_closed_cmd"]
        row = layer.hold_row()
        assert row[7] == 1.0  # the hold row says closed: the skill's first act keeps the hand closed
        for _ in range(5):
            layer.control_step(row)
        opened = list(row)
        opened[7] = 0.0
    grip = [s for s in hw.sent[len(sent):] if s[0] in ("gripper", "move", "grasp")]
    assert grip == []  # nothing sent to the gripper across the resets
    layer.control_step(opened)  # the run commands it: the hand opens
    assert hw.sent[-1] == ("gripper", False) or ("gripper", False) in hw.sent[-3:]


def test_a_partial_move_held_across_a_reset_is_not_undone_by_an_open_row(robot):
    hw = HoldingHardware({"kind": "move", "width_m": 0.025, "speed_mps": 0.05})  # left 25 mm apart by the last run
    layer = RobotLayer(hw, robot, robot.speed("normal"))
    layer.reset()
    assert layer.proprio(0)["gripper_command"]["width_m"] == 0.025
    for _ in range(3):
        layer.control_step(layer.hold_row())  # an open column: a move is open, so nothing is sent
    assert not [s for s in hw.sent if s[0] in ("gripper", "move", "grasp")]
    closed = layer.hold_row()
    closed[7] = 1.0
    layer.control_step(closed)
    assert ("gripper", True) in hw.sent


def test_a_hardware_that_doesnt_say_gets_the_first_command_as_before(robot):
    hw = Hardware()
    layer = RobotLayer(hw, robot, robot.speed("normal"))
    layer.reset()
    assert layer.proprio(0)["gripper_command"] is None
    layer.control_step(layer.hold_row())
    assert ("gripper", False) in hw.sent
