"""Capsules and pairs from chefbot.embodiments.self_collision for sandboxed FK."""
import numpy as np

KEEP_M = 0.07
CAPSULES = [
    (0, 'link0', (-0.09, 0.0, 0.06), (-0.06, 0.0, 0.06), 0.06),
    (1, 'link1', (0.0, 0.0, -0.333), (0.0, 0.0, -0.05), 0.06),
    (2, 'link2', (0.0, 0.0, -0.06), (0.0, 0.0, 0.06), 0.06),
    (3, 'link3', (0.0, 0.0, -0.22), (0.0, 0.0, -0.07), 0.06),
    (4, 'link4', (0.0, 0.0, -0.06), (0.0, 0.0, 0.06), 0.06),
    (5, 'link5', (0.0, 0.0, -0.31), (0.0, 0.0, -0.21), 0.06),
    (5, 'link5 forearm', (0.0, 0.08, -0.2), (0.0, 0.08, -0.06), 0.025),
    (6, 'link6', (0.0, 0.0, -0.07), (0.0, 0.0, 0.01), 0.05),
    (7, 'link7', (0.0, 0.0, -0.06), (0.0, 0.0, 0.08), 0.04),
    (7, 'hand', (np.float64(-0.03535533905932738), np.float64(-0.03535533905932738), 0.174), (np.float64(0.03535533905932738), np.float64(0.03535533905932738), 0.174), 0.04),
    (7, 'fingers', (0.0, 0.0, 0.19), (0.0, 0.0, 0.24), 0.03),
    (7, 'wrist camera', (0.028, -0.041, 0.122), (0.028, -0.041, 0.122), 0.035),
]
PAIRS = np.array([(0, 4), (0, 5), (0, 7), (0, 8), (0, 9), (0, 10), (0, 11), (1, 4), (1, 5), (1, 7), (1, 8), (1, 9), (1, 10), (1, 11), (2, 5), (2, 7), (2, 8), (2, 9), (2, 10), (2, 11), (3, 5), (3, 7), (3, 8), (3, 9), (3, 10), (3, 11)])

LINK = np.array([c[0] for c in CAPSULES])
START = np.array([c[2] for c in CAPSULES])
END = np.array([c[3] for c in CAPSULES])
RADIUS = np.array([c[4] for c in CAPSULES])


def capsule_segments(frames):
    transforms = np.array([np.eye(4), *frames])[LINK]
    def world(points):
        return np.einsum("nij,nj->ni", transforms[:, :3, :3], points) + transforms[:, :3, 3]
    return world(START), world(END)


def self_gap(frames, segments=None):
    start, end = capsule_segments(frames) if segments is None else segments
    i, j = PAIRS.T
    u, v = end[i]-start[i], end[j]-start[j]
    w = start[i]-start[j]
    def dot(a,b):
        return np.einsum("ij,ij->i",a,b)
    a, b, c, d, e = dot(u,u), dot(u,v), dot(v,v), dot(u,w), dot(v,w)
    # Endpoints against opposite segments plus the interior stationary point.
    def bounded(ratio, divisor):
        return np.clip(np.divide(ratio, divisor, out=np.zeros_like(ratio), where=divisor>1e-14), 0., 1.)
    def gap(s,t):
        return np.linalg.norm(w + u*s[:,None] - v*t[:,None], axis=1)-RADIUS[i]-RADIUS[j]
    zero, one = np.zeros_like(a), np.ones_like(a)
    distances = [gap(zero,bounded(e,c)),gap(one,bounded(e+b,c)),
                 gap(bounded(-d,a),zero),gap(bounded(b-d,a),one)]
    den = a*c-b*b
    distances.append(gap(bounded(b*e-c*d,den), bounded(a*e-b*d,den)))
    return float(np.min(distances))
