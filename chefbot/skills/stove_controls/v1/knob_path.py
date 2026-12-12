"""Solve the level pregrasp from both symmetric finger orientations."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from arm_clearance import KEEP_M, RADIUS, capsule_segments, self_gap
import fr3
import cookkit as K

# Match the command limits in embodiments/arms/fr3.yaml.
LIMITS = np.array([[-2.6837, 2.6837], [-1.7237, 1.7237], [-2.8407, 2.8407],
                   [-2.9821, -.2118], [-2.7465, 2.7465], [.6045, 4.4569], [-2.9559, 2.9559]])


# Reserve the volume above the knob access opening across the full counter.
# These offsets are conservative planning allowances in the observed knob frame.
EDGE_STANDOFF_M = .105
OPENING_ABOVE_KNOB_M = .10


def stove_gap(fs, segments, front):
    flange = fs[-1]
    direction = K.closing_dir(flange[:3, :3])
    offsets = np.array([-.04, .04])[:, None] * direction
    tips = (flange @ [0., 0., K.TIPS, 1.])[:3] + offsets
    roots = tips - .05 * flange[:3, 2]
    a = np.vstack([segments[0], roots])
    b = np.vstack([segments[1], tips])
    radius = np.r_[RADIUS, .012, .012]
    # Clip each centerline to the height band expanded by its capsule radius.
    height = front[2] + OPENING_ABOVE_KNOB_M - radius
    active = np.maximum(a[:, 2], b[:, 2]) >= height
    dz = b[:, 2] - a[:, 2]
    t = np.clip(np.divide(height-a[:, 2], dz, out=np.zeros_like(dz), where=abs(dz)>1e-12), 0., 1.)
    cross_x = a[:, 0] + t*(b[:, 0]-a[:, 0])
    far_x = np.maximum(np.where(a[:, 2]>=height, a[:, 0], cross_x),
                       np.where(b[:, 2]>=height, b[:, 0], cross_x))
    return np.min(front[0]-EDGE_STANDOFF_M-far_x[active]-radius[active], initial=np.inf)


def clearance(q, front):
    panel_x = front[0]
    fs = fr3.frames(q)
    tip = fs[-1] @ [0., 0., K.TIPS, 1.]
    points = np.array([f[:3, 3] for f in fs] + [tip[:3]])
    xy = np.vstack([points[:, :2], (points[:-1, :2]+points[1:, :2])/2])
    outside = (xy - [-.124, .161])*[1., -1.]
    pole = np.linalg.norm(np.maximum(outside, 0.), axis=1) + np.minimum(outside.max(axis=1), 0.) - .11
    segments = capsule_segments(fs)
    return min(stove_gap(fs, segments, front), self_gap(fs, segments) - KEEP_M, pole.min(), panel_x - points[:-1, 0].max() - .085, panel_x - tip[0] - .015)


# Starting points for IK from the verified 20 cm standoff simulation.
# Each solution is recomputed against the observed knob and actual arm pose.
STANDOFF_SEEDS = (
    [-.172, .527, -.015, -2.173, -.098, 4.260, .834],
    [.848, .652, -.573, -1.986, .576, 4.035, .776],
)


def segment(start, end, step_rad):
    if not np.isfinite(step_rad) or step_rad <= 0:
        raise ValueError("joint step must be finite and positive")
    steps = max(1, int(np.ceil(np.max(np.abs(end - start)) / step_rad)))
    return np.linspace(start, end, steps + 1)


# Open-space waypoint used on the recorded long-clockwise approach.
UNWIND = np.array([-.147, -.438, .118, -2.213, -.045, 3.025, -.820])
FLIPPED_GRASP = np.deg2rad([-9.6, 35.8, 7.2, -118.2, -4.5, 243.5, -136.5])
UNWOUND_SEED = np.deg2rad([-17, 27, 14, -138, -5, 248, -139])
SETTING_STEP_DEG = 22.5


def available_turn(wrist_rad, requested_deg):
    limit = LIMITS[6, 1] - .02 if requested_deg > 0 else LIMITS[6, 0] + .02
    room = max(0., np.sign(requested_deg) * np.degrees(limit - wrist_rad))
    return float(np.sign(requested_deg) * min(abs(requested_deg), SETTING_STEP_DEG * np.floor(room / SETTING_STEP_DEG)))


def descent_standoff(q, front, drop_m=.035):
    """Lower the open hand in front of the counter before leveling at the dial."""
    flange = fr3.flange(q)
    rot = K.turn([0, 1, 0], np.deg2rad(60.)) @ flange[:3, :3]
    goal = K.flange_for(rot, front - [.20, 0., drop_m], K.TIPS)
    def error(candidate):
        f = fr3.flange(candidate)
        return np.r_[f[:3, 3]-goal[:3, 3], .3*Rotation.from_matrix(f[:3, :3].T@goal[:3, :3]).as_rotvec(),
                     .0004*(candidate-q)]
    lo, hi = LIMITS.T
    stage = least_squares(error, q, bounds=(lo+.02, hi-.02), max_nfev=90).x
    return stage if np.linalg.norm(error(stage)[:6]) < .002 else None


def pregrasp(q0, front, step_rad, dial_deg=0., next_turn_deg=0.):
    rng = np.random.default_rng(42)
    lo, hi = LIMITS.T
    roll = K.turn([1, 0, 0], np.deg2rad(dial_deg))
    start_flange = fr3.flange(q0)
    start_tip = (start_flange @ [0., 0., K.TIPS, 1.])[:3]
    near_dial = start_flange[0, 2] > .95 and np.linalg.norm(start_tip-front) < .12
    rotations = [roll @ K.hand_frame([1,0,0], [0,sign,0]) for sign in (1,-1)]
    best = None
    seeds = [q0, *STANDOFF_SEEDS, *rng.normal(q0, .8, size=(16, 7)), *rng.uniform(lo+.1, hi-.1, size=(12,7))]
    if next_turn_deg:
        reference = FLIPPED_GRASP.copy()
        reference[6] += np.deg2rad(dial_deg)
        # Opposing finger orientations are equivalent. Wind the wrist for the requested direction.
        while reference[6] < lo[6]+.02:
            reference[6] += np.pi
        while reference[6] > hi[6]-.02:
            reference[6] -= np.pi
        seeds[:0] = [reference, UNWOUND_SEED]
    excursion = np.array([2.5, 2.5, 2.5, 2.5, 2.5, 2.85, 2.5])
    for seed in seeds:
        for rot in rotations:
            goal = K.flange_for(rot, front - [.045,0.,0.], K.TIPS)
            def residual(q):
                f = fr3.flange(q)
                return np.r_[f[:3,3]-goal[:3,3], .3*Rotation.from_matrix(f[:3,:3].T@rot).as_rotvec(), .0004*(q-(reference if next_turn_deg else q0))]
            q = least_squares(residual, np.clip(seed, lo+.02, hi-.02), bounds=(lo+.02,hi-.02), max_nfev=90).x
            if np.linalg.norm(residual(q)[:6]) > .002:
                continue
            turn = available_turn(q[6], next_turn_deg)
            if next_turn_deg and not turn:
                continue
            # Lower a vertically opened hand farther before approaching the lip.
            vertical = abs(K.closing_dir(rot)[2])
            stage = descent_standoff(q, front, .035 + .035 * vertical)
            if stage is None:
                continue
            routes = ([q0, stage, q], [q0, UNWIND, stage, q]) if next_turn_deg else ([q0, stage, q],)
            if near_dial:
                routes = ([q0, q], *routes)
            for route in routes:
                legs = list(zip(route, route[1:]))
                if any(np.any(abs(end - start) > excursion) for start, end in legs):
                    continue
                travel = sum(max(abs(end - start)) for start, end in legs)
                # Prefer the demonstrated elbow-down posture among full-turn routes.
                posture = np.linalg.norm(q[:3] - FLIPPED_GRASP[:3]) if next_turn_deg else 0.
                rank = (-abs(turn), travel + posture)
                if best is not None and rank >= best[0]:
                    continue
                if all(clearance(row, front) > 0 for start, end in legs for row in segment(start, end, .015)):
                    best = rank, legs
                    if next_turn_deg and turn == next_turn_deg:
                        break
        if best and not next_turn_deg and best[0][1] < 1.:
            break
    if best is None:
        return None
    pieces = [segment(start, end, step_rad) for start, end in best[1]]
    return np.vstack([pieces[0], *(piece[1:] for piece in pieces[1:])])


def flipped_pregrasp(q0, front, step_rad):
    """Unwind the wrist in open space and end 80 mm out for a close camera fix."""
    seed = UNWOUND_SEED
    rot = fr3.flange(FLIPPED_GRASP)[:3, :3]
    goal = K.flange_for(rot, front-.080*rot[:, 2], K.TIPS)
    def error(q):
        f = fr3.flange(q)
        return np.r_[f[:3, 3]-goal[:3, 3], .32*Rotation.from_matrix(rot.T@f[:3, :3]).as_rotvec(),
                     .00015*(q-seed)]
    lo, hi = LIMITS.T
    q = least_squares(error, seed, bounds=(lo+np.deg2rad(5), hi-np.deg2rad(5))).x
    if np.linalg.norm(error(q)[:6]) > .001:
        return None
    stage = descent_standoff(q, front)
    if stage is None:
        return None
    legs = ((q0, UNWIND), (UNWIND, stage), (stage, q))
    for start, end in legs:
        if not all(clearance(row, front) >= .012 for row in segment(start, end, .012)):
            return None
    return np.vstack([q0, *(segment(start, end, step_rad)[1:] for start, end in legs)])
