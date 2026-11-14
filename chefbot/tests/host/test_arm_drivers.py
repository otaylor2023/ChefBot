"""The arm's driver emulations a simulator runs: OpenSai's joint task (chefbot/host/opensai.py: the M qdd_d
feed-forward, a Ruckig error warned and survived) and the Franka driver's joint-limit safety and reflexes
(chefbot/host/franka.py, from FrankaPanda's redis_driver/main.cpp)."""

import warnings

import numpy as np
import pytest

from chefbot.host import franka as F

pytest.importorskip("ruckig")

MID = 0.5 * (F.POSITION_MIN + F.POSITION_MAX)


def test_the_joint_task_adds_the_trajectorys_acceleration_through_the_mass_matrix():
    from chefbot.host.opensai import JointController

    jc = JointController(0.002)
    jc.reset(np.zeros(7))
    jc.set_goal(np.full(7, 1.0))
    for _ in range(100):  # 0.2 s in: accelerating
        jc.update()
    assert np.abs(jc.qdd_d).max() > 0.1
    M = np.diag([2.0, 2.0, 1.5, 1.5, 0.3, 0.3, 0.2]) + 0.05
    q, qd = jc.q_d - 0.01, jc.qd_d.copy()
    pd = jc.kp * 0.01
    assert np.allclose(jc.torque(q, qd), pd)  # no model: the impedance alone
    assert np.allclose(jc.torque(q, qd, M), pd + M @ jc.qdd_d)
    assert np.allclose(jc.torque(q, qd, lambda v: M @ v), pd + M @ jc.qdd_d)  # or M v from the simulator


def test_a_ruckig_error_warns_and_restarts_the_trajectory_from_rest_as_opensai_does():
    from chefbot.host.opensai import JointController

    jc = JointController(0.002)
    jc.reset(np.zeros(7))
    jc.set_goal(np.full(7, 0.5))
    for _ in range(100):
        jc.update()
    q_before = jc.q_d.copy()
    jc.set_goal(np.full(7, np.nan))
    with pytest.warns(RuntimeWarning, match="OTG \\(Ruckig\\) failed"):
        q, _ = jc.update()  # no exception
    assert np.allclose(q, q_before) and jc.errors == 1
    assert jc.inp.current_velocity == [0.0] * 7 and jc.inp.current_acceleration == [0.0] * 7
    jc.set_goal(np.full(7, 0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2000):
            jc.update()
    assert np.allclose(jc.q_d, 0.5, atol=1e-6)


def test_the_fr3s_velocity_limits_depend_on_the_configuration():
    hi, lo = F.max_joint_velocity(MID), F.min_joint_velocity(MID)
    assert np.all(hi > 0) and np.all(lo < 0) and np.all(hi <= F.VELOCITY_LIMIT) and np.all(lo >= -F.VELOCITY_LIMIT)
    q = MID.copy()
    q[0] = F.POSITION_MAX[0] - 0.01  # near joint 1's upper limit: it may hardly move further up, freely down
    assert F.max_joint_velocity(q)[0] < 0.2 < 1.0 < -F.min_joint_velocity(q)[0]
    # main.cpp's formula for joint 1: min(3, max(0, -0.3 + sqrt(12 (2.7501 - q))))
    assert F.max_joint_velocity(np.zeros(7))[0] == pytest.approx(min(3.0, -0.3 + np.sqrt(12 * 2.7501)))


def test_the_driver_passes_safe_torques_and_saturates_at_098_of_the_limits():
    s = F.DriverSafety()
    tau = np.array([10.0, -5.0, 3.0, 1.0, 0.5, -0.2, 0.1])
    assert np.allclose(s.limit(tau, MID, np.zeros(7)), tau) and not s.limited.any()
    big = np.array([200.0, -200.0, 100.0, -100.0, 50.0, -50.0, 20.0])
    assert np.allclose(s.limit(big, MID, np.zeros(7)), np.sign(big) * 0.98 * F.TORQUE_LIMIT)


def test_the_driver_damps_then_holds_a_joint_off_its_position_limit():
    s, M = F.DriverSafety(), np.eye(7)
    q = MID.copy()
    q[0] = 0.5 * (F.SOFT_MAX[0] + F.HARD_MAX[0])  # the soft zone, moving up: damping ramps in, the torque kept
    dq = np.zeros(7)
    dq[0] = 0.5
    out = s.limit(np.full(7, 1.0), q, dq, M)
    assert s.pos_flag[0] == F.MAX_SOFT and out[0] == pytest.approx(1.0 - 0.5 * F.KV_SAFETY[0] * 0.5)
    assert np.allclose(out[1:], 1.0)  # the others through the limited joint's null space (decoupled M: unchanged)
    q[0] = F.SF_POSITION_MAX[0]  # the hard zone's end: the full holding torque pushing back, full damping
    out = s.limit(np.full(7, 50.0), q, dq, M)
    assert s.pos_flag[0] == F.MAX_HARD and out[0] == pytest.approx(-F.SF_TORQUE_LIMIT[0])  # (-87 - 7.5, saturated)
    q[0] = F.SF_POSITION_MIN[0] + 0.5 * (F.HARD_MIN[0] - F.SF_POSITION_MIN[0])  # the lower hard zone, halfway
    out = s.limit(np.full(7, -20.0), q, np.zeros(7), M)
    assert s.pos_flag[0] == F.MIN_HARD and out[0] == pytest.approx(0.75 * -20.0 + 0.25 * 87.0)


def test_the_driver_fades_a_joint_out_near_its_velocity_limit():
    s = F.DriverSafety()
    hi = F.max_joint_velocity(MID)
    dq = np.zeros(7)
    dq[4] = hi[4] - 0.75  # between the soft (0.9 inside) and hard (0.6 inside) bounds, halfway
    out = s.limit(np.full(7, 4.0), MID, dq, np.eye(7))
    assert s.vel_flag[4] == F.MAX_SOFT_VEL and out[4] == pytest.approx(2.0)


def test_the_firmware_reflexes():
    assert F.reflex(MID) is None
    q = MID.copy()
    q[3] = F.POSITION_MIN[3] - 0.01
    assert "joint 4" in F.reflex(q) and "joint_position_limits_violation" in F.reflex(q)
    assert "self_collision" in F.reflex(MID, self_contact=True)
