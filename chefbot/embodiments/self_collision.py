"""The FR3's own links kept apart: capsules on each link (Franka's coarse collision model, franka_description's
franka_arm.xacro collision cylinders with their end spheres: what the Franka's self-collision reflex guards, less its
safety distance), the Hand on its 27.25 mm holder, the printed fingers and the wrist D405, and the distance between
every pair of them that isn't joined at a joint.

    sc = SelfCollision(model)                 # the IK model (robot/arm/ik.py: bodies fr3_link0 .. fr3_link7)
    d, pair, (pa, ba), (pb, bb) = sc.closest(data)   # least surface distance (m), its pair's names, the points
    sc.pairs_within(data, 0.15)               # every pair nearer than that, with its closest points

Used by the QP (embodiments/arm_solvers/qp.py SelfCollisionLimit: the arm slides around itself as around the body's
keep-out) and the command guard (chefbot/host/guard.py: a commanded pose nearer than GUARD_M is refused).

Margins (surface to surface, between these capsules): the Franka stops itself on its own model, which is these
capsules grown by a safety distance (franka_description's self-collision links: 3 cm each), so two raw capsules
nearer than ~6 cm may trip it. On 2026-11-10 it tripped after the pregrasp of v163's low close handle, where the
arm was 6.05 cm apart (link3, link5) and still folding (the offline replay: 4.0 cm, link2 and link6, the elbow at its
limit). The controller keeps KEEP_M = 0.07 (READY is 9.7 cm; the labs' grasps and pulls 8.7-9.3); the guard refuses a
command under GUARD_M = 0.05 (inside the controller's margin: it fires only where the controller was bypassed or
forced, act_joints or a jump), moving apart from nearer always allowed.
"""

from __future__ import annotations

import mujoco
import numpy as np

KEEP_M = 0.07  # the controller's least distance between two of the arm's capsules
ACTIVE_M = 0.20  # pairs nearer than this are constrained
GUARD_M = 0.05  # the command guard refuses a pose nearer than this

R2 = np.sqrt(0.5)
# body -> [(name, p0, p1, radius)] in the body's frame (MuJoCo Menagerie FR3: the franka_description link frames)
CAPSULES = {
    "fr3_link0": [("link0", (-0.09, 0.0, 0.06), (-0.06, 0.0, 0.06), 0.06)],
    "fr3_link1": [("link1", (0.0, 0.0, -0.333), (0.0, 0.0, -0.05), 0.06)],
    "fr3_link2": [("link2", (0.0, 0.0, -0.06), (0.0, 0.0, 0.06), 0.06)],
    "fr3_link3": [("link3", (0.0, 0.0, -0.22), (0.0, 0.0, -0.07), 0.06)],
    "fr3_link4": [("link4", (0.0, 0.0, -0.06), (0.0, 0.0, 0.06), 0.06)],
    "fr3_link5": [("link5", (0.0, 0.0, -0.31), (0.0, 0.0, -0.21), 0.06), ("link5 forearm", (0.0, 0.08, -0.20), (0.0, 0.08, -0.06), 0.025)],
    "fr3_link6": [("link6", (0.0, 0.0, -0.07), (0.0, 0.0, 0.01), 0.05)],
    "fr3_link7": [("link7", (0.0, 0.0, -0.06), (0.0, 0.0, 0.08), 0.04),
                  # the Hand (on the holder: flange 0.107 + 0.02725, turned -45 deg), its body across the fingers
                  ("hand", (-0.05 * R2, -0.05 * R2, 0.174), (0.05 * R2, 0.05 * R2, 0.174), 0.04),
                  ("fingers", (0.0, 0.0, 0.19), (0.0, 0.0, 0.24), 0.03),
                  ("wrist camera", (0.028, -0.041, 0.122), (0.028, -0.041, 0.122), 0.035)],
}  # fmt: skip
# The pairs checked: the wrist and the hand (link5's lower end, link6, link7, the Hand, the fingers, the wrist camera)
# against the base, the shoulder and the upper arm (link0 .. link3), and the elbow (link4) against the base and the
# shoulder column (link0, link1). Not the upper arm against the column (link1, link3: they meet at the shoulder by
# design, ~0 apart at READY), nor neighbours at a joint, nor the wrist's own pieces against each other.
ORDER = [f"fr3_link{i}" for i in range(8)]
WRIST = {"link5", "link6", "link7", "hand", "fingers", "wrist camera"}
ARM = {"link0", "link1", "link2", "link3"}


def _checked(a: str, b: str) -> bool:
    if {a, b} <= WRIST | ARM and ((a in WRIST) != (b in WRIST)):
        return True
    return "link4" in (a, b) and ({a, b} - {"link4"}) <= {"link0", "link1"}


def _seg_seg(p0, p1, q0, q1):
    """Closest points of segments p0p1 and q0q1."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return p0, q0
    if a < 1e-12:
        return p0, q0 + np.clip(f / e, 0, 1) * d2
    c = d1 @ r
    if e < 1e-12:
        return p0 + np.clip(-c / a, 0, 1) * d1, q0
    b = d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return p0 + s * d1, q0 + t * d2


class SelfCollision:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.caps = [(name, model.body(b).id, np.array(p0, float), np.array(p1, float), r)
                     for b, cs in CAPSULES.items() for name, p0, p1, r in cs]  # fmt: skip
        self.pairs = [(i, j) for i in range(len(self.caps)) for j in range(i + 1, len(self.caps))
                      if _checked(self.caps[i][0], self.caps[j][0])]  # fmt: skip

    def _world(self, data, k):
        _, b, p0, p1, r = self.caps[k]
        R, x = data.xmat[b].reshape(3, 3), data.xpos[b]
        return x + R @ p0, x + R @ p1, r

    def distances(self, data):
        """[(d, i, j, point on i, point on j)] for every checked pair (surface distance, negative: overlapping)."""
        world = [self._world(data, k) for k in range(len(self.caps))]
        out = []
        for i, j in self.pairs:
            a0, a1, ra = world[i]
            b0, b1, rb = world[j]
            pa, pb = _seg_seg(a0, a1, b0, b1)
            c = float(np.linalg.norm(pa - pb))
            n = (pa - pb) / c if c > 1e-9 else np.array([0.0, 0.0, 1.0])
            out.append((c - ra - rb, i, j, pa - n * ra, pb + n * rb))
        return out

    def closest(self, data):
        d, i, j, pa, pb = min(self.distances(data), key=lambda t: t[0])
        return d, (self.caps[i][0], self.caps[j][0]), (pa, self.caps[i][1]), (pb, self.caps[j][1])

    def pairs_within(self, data, dist: float):
        return [t for t in self.distances(data) if t[0] < dist]

    def name(self, k: int) -> str:
        return self.caps[k][0]
