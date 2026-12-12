"""Continuous FR3 joint solutions for the upright carry and lip-pivot arc."""
import numpy as np
from scipy.spatial.transform import Rotation
from bowl_kinematics import fk, solve
from fr3 import frames
from link_bounds import DIRECTIONS, BOUNDS

LIMITS = np.array([[-2.7437,2.7437],[-1.7837,1.7837],[-2.9007,2.9007],[-3.0421,-.1518],
                   [-2.8065,2.8065],[.5445,4.5169],[-3.0159,3.0159]])


def connect(start, end, end_pose):
    first = fk(start)
    spin = Rotation.from_matrix(first[:3, :3].T @ end_pose[:3, :3]).as_rotvec()
    qs = [start]
    for t in np.linspace(0, 1, 25)[1:]:
        pose = first.copy()
        pose[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(t * spin).as_matrix()
        pose[:3, 3] += t * (end_pose[:3, 3] - first[:3, 3])
        seed = (1 - t) * start + t * end
        q = solve(pose, seed, .9)
        if q is None or np.max(abs(q - qs[-1])) > .19:
            return None
        qs.append(q)
    return qs


def wrist_gap(q, surface_z):
    # The convex support planes and enclosing spheres describe the actual link
    # meshes. Bound their downward extent even between tabulated directions.
    transforms = frames(q)
    lowest = np.inf
    for link in (5, 6, 7):
        F = transforms[link-1]
        center, radius, support = BOUNDS[link]
        down = -F[2, :3]
        extent = min(down @ center + radius,
                     np.min(support + (down - DIRECTIONS) @ center +
                            radius * np.linalg.norm(down - DIRECTIONS, axis=1)))
        lowest = min(lowest, F[2, 3] - extent)
    return lowest - surface_z


def path_gap(qs, surface_z):
    gap = wrist_gap(qs[0], surface_z)
    for a, b in zip(qs, qs[1:]):
        count = max(1, int(np.ceil(np.max(abs(b - a)) / .015)))
        for q in np.linspace(a, b, count + 1)[1:]:
            gap = min(gap, wrist_gap(q, surface_z))
    return gap


def plan(start, poses, surface_z=None, prepared=None, diagnostics=None, path_clear=None):
    best, best_score = None, -np.inf
    def rejected(reason):
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1
    for bias in ([None] if prepared is not None else []) + [0., .65, -.65]:
        if bias is None:
            # Refine the saved joint branch against the measured grasp pose.
            upright = solve(poses[0], prepared[1][0], .20)
        else:
            seed = np.array(start)
            seed[2] += bias
            upright = solve(poses[0], seed, 2.6)
        if upright is None:
            rejected("upright pose unreachable")
            continue
        carry = connect(start, upright, poses[0])
        if carry is None:
            rejected("carry disconnected")
            continue
        arc = [carry[-1]]
        for i, pose in enumerate(poses[1:], 1):
            q = solve(pose, prepared[1][i] if bias is None else arc[-1], .25)
            if q is None or np.max(abs(q - arc[-1])) > .16:
                break
            arc.append(q)
        if len(arc) != len(poses):
            rejected(f"tilt disconnected at waypoint {len(arc)}")
            continue
        qs = np.vstack([carry, arc])
        margin = float(np.minimum(qs - LIMITS[:, 0], LIMITS[:, 1] - qs).min())
        if surface_z is not None and path_gap(qs, surface_z) < .025:
            rejected("cooktop clearance")
            continue
        if margin <= .15:
            rejected("joint limit margin")
        if path_clear is not None and not path_clear(qs):
            rejected("carton clearance")
            continue
        if margin > .15 and margin > best_score:
            best, best_score = (carry, arc, margin), margin
            if bias is None:
                return best
    return best


def stream(robot, qs, is_held, grip=1., surface_z=None, path_clear=None):
    # Ease time across the whole path. Interpolate by joint distance to keep
    # adjacent rows within the normal profile, including at short waypoints.
    qs = np.asarray(qs)
    distances = np.r_[0., np.cumsum(np.max(abs(np.diff(qs, axis=0)), axis=1))]
    step = min(.021, robot.proprio()["joint_step_limit_rad"])
    if not np.isfinite(step) or step <= 0:
        return False
    ticks = max(8, int(np.ceil(1.5 * distances[-1] / step)))
    t = np.linspace(0., 1., ticks + 1)[1:]
    t = distances[-1] * t*t*(3 - 2*t)
    rows = np.column_stack([np.interp(t, distances, col) for col in qs.T])
    state = robot.proprio()
    for i in range(0, len(rows), 6):
        batch = rows[i:i+6]
        if path_clear and not path_clear(np.vstack([state["arm_q"], batch])):
            return False
        state = robot.act_joints([q.tolist() + [grip] for q in batch])["proprio"]
        if surface_z is not None and wrist_gap(state["arm_q"], surface_z) < .015:
            robot.log("measured wrist clearance below 15 mm")
            return False
        if not is_held(state) or np.max(abs(state["arm_q"] - batch[-1])) > .22:
            return False
    for _ in range(8):
        if path_clear and not path_clear(np.asarray([state["arm_q"], qs[-1]])):
            return False
        if np.max(abs(state["arm_q"] - qs[-1])) < .045:
            return True
        state = robot.act_joints([qs[-1].tolist() + [grip]] * 3)["proprio"]
        if not is_held(state):
            return False
    return False
