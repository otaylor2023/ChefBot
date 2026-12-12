"""Plan short, reversible joint segments from measured joints in the arm root frame."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import fr3
import link_bounds

# Host workspace limits with 0.10 rad spare, as in interface/workspace.py.
LIMITS = np.array([[-2.7437, 2.7437], [-1.7837, 1.7837], [-2.9007, 2.9007],
                   [-3.0421, -.1518], [-2.8065, 2.8065], [.5445, 4.5169], [-3.0159, 3.0159]])


def pole_clearances(frames):
    """Signed distances at the host guard's joint, fingertip and midpoint samples (metres)."""
    points = np.array([f[:3, 3] for f in frames] + [(frames[-1] @ [0., 0., .1395, 1.])[:3]])
    xy = np.vstack((points[:, :2], (points[1:, :2] + points[:-1, :2]) / 2))
    # Sandbox copy of tidybot_fr3's front-right pole corner and link inflation.
    outside = (xy - [-.124, .161]) * [1., -1.]
    return np.linalg.norm(np.maximum(outside, 0.), axis=1) + np.minimum(outside.max(axis=1), 0.) - .11


def clear(q, rim_z):
    if not np.isfinite(q).all() or not np.isfinite(rim_z):
        return False
    if np.any(q < LIMITS[:, 0] + .10) or np.any(q > LIMITS[:, 1] - .10):
        return False
    frames = fr3.frames(q)
    if pole_clearances(frames).min() <= 0.:
        return False
    flange = frames[-1]
    points = [np.zeros(3)] + [f[:3, 3] for f in frames]
    points.append((flange @ [0., 0., .1395, 1.])[:3])
    # From the marked stove_front pose the stove starts ~0.27 m forward of
    # joint 1. Use 0.25 m as the front edge and bound the entire cooktop
    # by the cookware rim height. Inflate for links and wrist camera.
    for index, (a, b) in enumerate(zip(points, points[1:])):
        samples = np.linspace(a, b, 41)
        # The final segment runs from flange to fingertips. Keep the larger
        # envelope around the flange/camera and 6.5 cm around the fingers.
        radius = np.linspace(.11, .065, len(samples)) if index == len(points) - 2 else .11
        if np.any((samples[:, 0] >= .25 - radius) & (samples[:, 2] <= rim_z + radius)):
            return False
    return True


def solve(target, seed):
    def residual(q):
        frames = fr3.frames(q)
        flange = frames[-1]
        angle = Rotation.from_matrix(target[:3, :3].T @ flange[:3, :3]).as_rotvec()
        return np.r_[flange[:3, 3] - target[:3, 3], .2 * angle, .0005 * (q - seed),
                     2 * np.minimum(0., pole_clearances(frames) - .015)]

    low = np.maximum(seed - .18, LIMITS[:, 0] + .10)
    high = np.minimum(seed + .18, LIMITS[:, 1] - .10)
    if np.any(low >= high):
        return None
    q = least_squares(residual, np.clip(seed, low, high), bounds=(low, high), max_nfev=40).x
    error = residual(q)
    if np.linalg.norm(error[:3]) > .003 or np.linalg.norm(error[3:6]) > .005:
        return None
    return q


def segment(q0, q1, rim_z):
    count = max(2, int(np.ceil(np.max(np.abs(q1 - q0)) / .008)) + 1)
    return all(clear(q, rim_z) for q in np.linspace(q0, q1, count))


def plan(seed, targets, rim_z):
    path = [np.array(seed, float)]
    for target in targets:
        q = solve(target, path[-1])
        if q is None or not segment(path[-1], q, rim_z):
            return None
        path.append(q)
    return path


BODY_CLEARANCE = .030 + .015
EMPTY_DEPARTURE_CLEARANCE = .020 + .015


def receding_carry_points(q, start, end, tree):
    """Certify individual link/point pairs for an upright, fixed-joint straight slide."""
    if not np.array_equal(start[:3, :3], end[:3, :3]):
        return {}
    displacement = end[:3, 3] - start[:3, 3]
    frames = fr3.frames(q)
    certified = {}
    for link, (center, radius, supports) in link_bounds.BOUNDS.items():
        pose = start @ frames[link - 1]
        rotation = pose[:3, :3]
        origin = pose[:3, 3]
        ids = np.asarray(tree.query_ball_point(rotation @ center + origin, radius + BODY_CLEARANCE), int)
        gain = -link_bounds.DIRECTIONS @ (rotation.T @ displacement)
        for offset in range(0, len(ids), 512):
            group = ids[offset:offset + 512]
            local = (tree.data[group] - origin) @ rotation
            gaps = local @ link_bounds.DIRECTIONS.T - supports
            # A single separating plane must witness both endpoints. Its gap
            # varies linearly, so the full outbound and retraced segment clear it.
            faces = gaps.argmax(axis=1)
            initial = gaps[np.arange(len(group)), faces]
            growth = gain[faces]
            mask = ((initial > EMPTY_DEPARTURE_CLEARANCE) & (initial <= BODY_CLEARANCE)
                    & (growth > 0) & (initial + growth > BODY_CLEARANCE))
            if mask.any():
                certified.setdefault(link, set()).update(group[mask])
    return certified


def nearest_observed(q, base, tree, receding=None, violations_only=False):
    """Check scanned obstacles against arm-link envelopes and the attached hand/camera."""
    frames = fr3.frames(q)
    points = [np.zeros(3)] + [f[:3, 3] for f in frames]
    points.append((frames[-1] @ [0, 0, .1395, 1])[:3])
    points = np.asarray(points) @ base[:3, :3].T + base[:3, 3]
    samples = np.linspace(points[:-1], points[1:], 25, axis=1)
    radii = np.full(samples.shape[:2], .11)
    radii[-1] = np.linspace(.11, .065, 25)
    keep = ~np.isin(np.arange(len(samples)), [4, 5, 6])
    centers = samples[keep].reshape(-1, 3)
    thresholds = radii[keep].ravel() + .015
    # A clearance decision needs only points within the largest sample
    # threshold. Avoid a full nearest-neighbour search in open space.
    limit = np.nextafter(thresholds.max(), np.inf) if violations_only else np.inf
    distances, indices = tree.query(centers, distance_upper_bound=limit)
    k = int(np.argmin(distances - thresholds))
    best = {"margin_m": np.inf}
    if np.isfinite(distances[k]):
        best = {"link_segment": int(np.arange(len(samples))[keep][k // samples.shape[1]]),
                "axis_odom_m": centers[k].tolist(), "scan_odom_m": tree.data[indices[k]].tolist(),
                "distance_m": float(distances[k]), "threshold_m": float(thresholds[k]),
                "margin_m": float(distances[k] - thresholds[k])}

    # For the elbow and forearm, bound the hardware surface in its actual link
    # frame. Keep the configured 30 mm body spare plus 15 mm for depth error.
    spare = BODY_CLEARANCE
    for link, (center, radius, supports) in link_bounds.BOUNDS.items():
        pose = base @ frames[link - 1]
        world_center = pose[:3, :3] @ center + pose[:3, 3]
        nearby = tree.query_ball_point(world_center, radius + spare)
        if receding and link in receding:
            nearby = [i for i in nearby if i not in receding[link]]
        for start in range(0, len(nearby), 512):
            pts = tree.data[nearby[start:start + 512]]
            local = (pts - pose[:3, 3]) @ pose[:3, :3]
            # Outside any supporting plane by more than 'spare' guarantees
            # clearance from the entire mesh. Test every nearby depth point.
            surface_gap = np.max(local @ link_bounds.DIRECTIONS.T - supports, axis=1)
            closest = int(np.argmin(surface_gap))
            margin = float(surface_gap[closest] - spare)
            if margin < best["margin_m"]:
                best = {"body_link": link, "scan_odom_m": pts[closest].tolist(),
                        "surface_clearance_lower_bound_m": float(surface_gap[closest]),
                        "required_surface_clearance_m": spare, "margin_m": margin}
    return best


def observed_clear(q, base, tree):
    return nearest_observed(q, base, tree, violations_only=True)["margin_m"] > 0


def observed_path_clear(path, base, tree):
    if not len(path) or not observed_clear(path[0], base, tree):
        return False
    for a, b in zip(path, path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / .02)))
        if not all(observed_clear(q, base, tree) for q in np.linspace(a, b, n + 1)[1:]):
            return False
    return True
