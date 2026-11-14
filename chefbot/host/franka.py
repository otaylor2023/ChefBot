"""The FR3's arm driver as it runs on the robot, for a simulator's arm: the joint-limit safety of the torque driver
OpenSai uses (github.com/manips-sai/FrankaPanda redis_driver/main.cpp, robot type FR3, useConservativeBounds false:
the line numbers below are that file's), applied to the torques the joint controller sends, and the Franka's firmware
reflexes that stop the arm (the driver then stops publishing: the robot layer's "arm driver isn't publishing" fault).

    safety = DriverSafety()
    tau_sent = safety.limit(tau, q, dq, M)      # every 1 kHz cycle: what the arm gets (gravity is the Franka's own)
    why = reflex(q, self_contact=False)         # None, or why Franka's firmware would stop the arm now

The driver (main.cpp's torque_control_callback, ~311-560), per cycle:
  - position limits (~363-383, ~427-454): inside the soft zone (9 deg inside the limits, `soft_*_angles`) a joint is
    free; between the soft and hard zones (9 .. 6 deg) its torque gets a damping ramp -alpha kv_safety dq; past the hard
    zone (6 deg .. the limit x 0.98) the commanded torque blends quadratically into a full-limit holding torque pushing
    away, plus the full damping.
  - velocity limits (~385-408, ~456-497), only on joints inside the position zones: the FR3's configuration-dependent
    limits (getMaxJointVelocity / getMinJointVelocity, ~110-130), less 0.9 / 0.6 rad/s (main.cpp uses pos_zones x
    vel_tol there, ~334-337); between the soft and hard velocity bounds the torque fades out linearly; past the hard
    bound a small opposing torque (alpha^4 x 1% of the torque limit).
  - the limited joints' torques replace theirs, the rest pass through the dynamically consistent null space of the
    limited joints (~498-508: tau = tau_limited + N_s^T tau).
  - saturation at 0.98 x {87 x4, 12 x3} N m (~521-535).
The collision behaviour (setCollisionBehavior, ~314) is 100 N m / 100 N everywhere, above the FR3's torque limits, so
its external-force reflex never trips: not modelled. Its Cartesian safety (safety_enabled false, ~563) is off.

Franka's firmware reflexes (above the driver; libfranka raises and the driver exits, ~606-610): a joint past its position
limit (the datasheet's, joint_position_*_default), and the arm's own links in contact (its self-collision avoidance,
which on the robot trips on a model of the links a little before they touch: here on contact). A simulator's arm stops
there (its brakes) and its driver publishes nothing more.
"""

from __future__ import annotations

import math

import numpy as np

# main.cpp ~221-235: the FR3's specifications
POSITION_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
POSITION_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
VELOCITY_LIMIT = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])  # the "conservative rectangle" cap of the formulas
TORQUE_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
KV_SAFETY = np.array([15.0, 15.0, 15.0, 10.0, 5.0, 5.0, 5.0])
POS_ZONES = (6.0, 9.0)  # hard, soft (x ANGLE_TOL)
VEL_ZONES = (6.0, 8.0)  # hard, soft (x VEL_TOL): the rectangle bounds' (unused on the FR3 with config bounds)
# ~257-266
DEFAULT_SF = 0.98  # max violation safety factor
ANGLE_TOL = math.radians(1.0)
VEL_TOL = 0.1  # rad/s

SF_POSITION_MAX, SF_POSITION_MIN = DEFAULT_SF * POSITION_MAX, DEFAULT_SF * POSITION_MIN
SF_TORQUE_LIMIT = DEFAULT_SF * TORQUE_LIMIT
SOFT_MIN = SF_POSITION_MIN + POS_ZONES[1] * ANGLE_TOL  # ~283-286
HARD_MIN = SF_POSITION_MIN + POS_ZONES[0] * ANGLE_TOL
SOFT_MAX = SF_POSITION_MAX - POS_ZONES[1] * ANGLE_TOL
HARD_MAX = SF_POSITION_MAX - POS_ZONES[0] * ANGLE_TOL

# ~110-130: getMaxJointVelocity / getMinJointVelocity's (offset, gain, reach) per joint
_VMAX = [(-0.3, 12.0, 2.75010), (-0.2, 5.17, 1.79180), (-0.2, 7.00, 2.90650), (-0.3, 8.00, -0.1458),
         (-0.35, 34.0, 2.81010), (-0.35, 11.0, 4.52050), (-0.35, 34.0, 3.01960)]  # fmt: skip
_VMIN = [(0.3, 12.0, 2.75010), (0.2, 5.17, 1.79180), (0.2, 7.00, 2.90650), (0.3, 8.00, 3.04810),
         (0.35, 34.0, 2.81010), (0.35, 11.0, -0.54092), (0.35, 34.0, 3.01960)]  # fmt: skip

SAFE, MIN_SOFT, MIN_HARD, MAX_SOFT, MAX_HARD, MIN_SOFT_VEL, MIN_HARD_VEL, MAX_SOFT_VEL, MAX_HARD_VEL = range(9)


def max_joint_velocity(q) -> np.ndarray:
    """main.cpp getMaxJointVelocity: the FR3's upper joint velocity limit at q (smaller near the upper position limit)."""
    return np.array([min(VELOCITY_LIMIT[i], max(0.0, a + math.sqrt(max(0.0, k * (r - float(q[i]))))))
                     for i, (a, k, r) in enumerate(_VMAX)])  # fmt: skip


def min_joint_velocity(q) -> np.ndarray:
    """main.cpp getMinJointVelocity: the lower limit (negative) at q."""
    return np.array([max(-VELOCITY_LIMIT[i], min(0.0, a - math.sqrt(max(0.0, k * (r + float(q[i]))))))
                     for i, (a, k, r) in enumerate(_VMIN)])  # fmt: skip


def _blend(val: float, low: float, high: float) -> float:
    """main.cpp getBlendingCoeff."""
    return min(max((val - low) / (high - low), 0.0), 1.0)


class DriverSafety:
    """main.cpp's per-cycle joint-limit safety and torque saturation (see the module docstring)."""

    def __init__(self):
        self.pos_flag = [SAFE] * 7
        self.vel_flag = [SAFE] * 7
        self.limited = np.zeros(7, bool)  # the last cycle's limited joints (for a caller's record)

    def limit(self, tau, q, dq, M=None) -> np.ndarray:
        """The torques sent to the arm for the controller's `tau` at the measured q, dq. M: the arm's 7x7 mass matrix
        (the projection of the unlimited joints' torques; or a function giving it, called only when a joint is limited;
        identity when not given)."""
        tau = np.asarray(tau, float).copy()
        q, dq = np.asarray(q, float), np.asarray(dq, float)
        vlo, vhi = min_joint_velocity(q), max_joint_velocity(q)
        soft_vmin, hard_vmin = vlo + POS_ZONES[1] * VEL_TOL, vlo + POS_ZONES[0] * VEL_TOL  # ~334-337 (pos_zones, as there)
        soft_vmax, hard_vmax = vhi - POS_ZONES[1] * VEL_TOL, vhi - POS_ZONES[0] * VEL_TOL
        limited = np.zeros(7, bool)
        for i in range(7):  # ~363-383
            if SOFT_MIN[i] < q[i] < SOFT_MAX[i]:
                self.pos_flag[i] = SAFE
            elif q[i] < HARD_MIN[i]:
                self.pos_flag[i], limited[i] = MIN_HARD, True
            elif q[i] < SOFT_MIN[i]:
                self.pos_flag[i], limited[i] = MIN_SOFT, True
            elif q[i] > HARD_MAX[i]:
                self.pos_flag[i], limited[i] = MAX_HARD, True
            elif q[i] > SOFT_MAX[i]:
                self.pos_flag[i], limited[i] = MAX_SOFT, True
        for i in range(7):  # ~385-408
            if self.pos_flag[i] != SAFE:
                self.vel_flag[i] = SAFE
            elif soft_vmin[i] < dq[i] < soft_vmax[i]:
                self.vel_flag[i] = SAFE
            elif dq[i] > hard_vmax[i]:
                self.vel_flag[i], limited[i] = MAX_HARD_VEL, True
            elif dq[i] > soft_vmax[i]:
                self.vel_flag[i], limited[i] = MAX_SOFT_VEL, True
            elif dq[i] < hard_vmin[i]:
                self.vel_flag[i], limited[i] = MIN_HARD_VEL, True
            elif dq[i] < soft_vmin[i]:
                self.vel_flag[i], limited[i] = MIN_SOFT_VEL, True
        self.limited = limited
        if limited.any():
            tl = np.zeros(7)
            for i in range(7):  # ~429-497
                p, v = self.pos_flag[i], self.vel_flag[i]
                if p == MIN_SOFT:
                    tl[i] = tau[i] - _blend(q[i], SOFT_MIN[i], HARD_MIN[i]) * KV_SAFETY[i] * dq[i]
                elif p == MAX_SOFT:
                    tl[i] = tau[i] - _blend(q[i], SOFT_MAX[i], HARD_MAX[i]) * KV_SAFETY[i] * dq[i]
                elif p == MIN_HARD:
                    a = _blend(q[i], HARD_MIN[i], SF_POSITION_MIN[i])
                    tl[i] = (1 - a * a) * tau[i] + a * a * TORQUE_LIMIT[i] - KV_SAFETY[i] * dq[i]
                elif p == MAX_HARD:
                    a = _blend(q[i], HARD_MAX[i], SF_POSITION_MAX[i])
                    tl[i] = (1 - a * a) * tau[i] - a * a * TORQUE_LIMIT[i] - KV_SAFETY[i] * dq[i]
                elif v == MIN_SOFT_VEL:
                    tl[i] = (1 - _blend(dq[i], soft_vmin[i], hard_vmin[i])) * tau[i]
                elif v == MAX_SOFT_VEL:
                    tl[i] = (1 - _blend(dq[i], soft_vmax[i], hard_vmax[i])) * tau[i]
                elif v == MIN_HARD_VEL:
                    tl[i] = _blend(dq[i], hard_vmin[i], -VELOCITY_LIMIT[i]) ** 4 * TORQUE_LIMIT[i] * 1e-2
                elif v == MAX_HARD_VEL:
                    tl[i] = -_blend(dq[i], hard_vmax[i], VELOCITY_LIMIT[i]) ** 4 * TORQUE_LIMIT[i] * 1e-2
            # ~498-508: the rest through the limited joints' dynamically consistent null space
            Minv = np.eye(7) if M is None else np.linalg.inv(np.asarray(M() if callable(M) else M, float))
            J = np.eye(7)[limited]
            Lam = np.linalg.inv(J @ Minv @ J.T)
            N = np.eye(7) - Minv @ J.T @ Lam @ J
            tau = tl + N.T @ tau
        return np.clip(tau, -SF_TORQUE_LIMIT, SF_TORQUE_LIMIT)  # ~521-535


def reflex(q, self_contact: bool = False) -> str | None:
    """Why Franka's firmware would stop the arm now (None: it wouldn't): a joint past its position limit, the arm's
    own links touching."""
    q = np.asarray(q, float)
    for i in range(7):
        if q[i] > POSITION_MAX[i] or q[i] < POSITION_MIN[i]:
            return f"joint {i + 1} at {q[i]:.3f} rad, past its limit ({POSITION_MIN[i]} .. {POSITION_MAX[i]}): joint_position_limits_violation"
    if self_contact:
        return "the arm's links touching each other: self_collision_avoidance_violation"
    return None
