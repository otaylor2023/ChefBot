"""Swept carton clearance in the stationary base's odometry frame."""
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

import cookkit as K
from fr3 import frames
from arm_clearance import CAPSULES, RADIUS, capsule_segments

# The finger pads and palm are at the intended grasp. Other links and the
# wrist camera move with the arm and must be checked at each configuration.
FREE_LINKS = np.array([c[1] not in ("fingers", "hand") for c in CAPSULES])

PADDING = .015
# Conservative reach from each FR3 joint to any point on a supported carton.
REACH = np.array([1.65, 1.65, 1.35, 1.35, .98, .89, .80])
SAMPLE_MARGIN = .005


class CartonClearance:
    def __init__(self, grasp, grip, lip, forward, height, thickness, rim, pot, obs):
        length = (lip - grip) @ forward + .024
        axes = np.column_stack((forward, np.cross([0., 0., 1.], forward), [0., 0., 1.]))
        center = lip - .5 * length * forward - np.array([0., 0., height / 2])
        half = np.array([length, thickness, height]) / 2
        self.support = center[2] - half[2]
        self.half = half
        self.base = K.planar(*grasp["base_pose_odom"])
        flange = np.asarray(grasp["flange_pose_odom"])
        self.local_center = flange[:3, :3].T @ (center - flange[:3, 3])
        self.local_axes = flange[:3, :3].T @ axes
        self.corners = np.array(list(product((-1., 1.), repeat=3))) * half
        self.vessels = [(np.asarray(v["center"])[:2], v["radius"], v["top"]) for v in (rim, pot)]
        clouds = []
        for cam in obs["cameras"].values():
            if cam.get("depth") is None:
                continue
            points = K.cloud(cam)
            points = points[(cam["depth"] > .08) & np.isfinite(points).all(axis=2)]
            # Remove the carton at pickup. Its supporting plane is modeled separately.
            points = points[np.any(np.abs((points-center) @ axes) > half+.004, axis=1)
                            & (points[:, 2] > self.support+.004)]
            if len(points):
                # Each retained voxel is represented at its center; clearance includes its radius.
                clouds.append(np.unique(np.floor(points/.008).astype(int), axis=0)*.008+.004)
        if not clouds:
            raise ValueError("No usable obstacle depth around the carton and cookware")
        self.tree = cKDTree(np.vstack(clouds))

    def clear(self, q, pickup=False):
        links = frames(q)
        F = self.base @ links[-1]
        axes = F[:3, :3] @ self.local_axes
        center = F[:3, :3] @ self.local_center + F[:3, 3]
        corners = center + self.corners @ axes.T
        low, high = corners.min(axis=0), corners.max(axis=0)
        pad = PADDING + SAMPLE_MARGIN
        # Contact with the original support is expected only during vertical liftoff.
        if low[2] < self.support + (-.003 if pickup else pad):
            return False
        for xy, radius, top in self.vessels:
            nearest = np.clip(xy, low[:2], high[:2])
            if low[2] <= top + pad and np.linalg.norm(nearest-xy) <= radius + pad:
                return False
        # Clip each robot capsule centerline against the radius-expanded carton.
        a, b = capsule_segments(links)
        def carton_frame(pts):
            return ((pts[FREE_LINKS] @ self.base[:3, :3].T + self.base[:3, 3]) - center) @ axes
        a, b = carton_frame(a), carton_frame(b)
        extent = self.half + pad + RADIUS[FREE_LINKS, None]
        direction = b-a
        parallel = abs(direction) < 1e-10
        divisor = np.where(parallel, 1., direction)
        t0, t1 = (-extent-a)/divisor, (extent-a)/divisor
        enter = np.maximum(0., np.max(np.where(parallel, -np.inf, np.minimum(t0,t1)), axis=1))
        leave = np.minimum(1., np.min(np.where(parallel, np.inf, np.maximum(t0,t1)), axis=1))
        if np.any((enter <= leave) & ~np.any(parallel & (abs(a) > extent), axis=1)):
            return False
        inflated = self.half + pad + .007
        near = self.tree.query_ball_point(center, np.linalg.norm(inflated))
        if not near:
            return True
        local = (self.tree.data[near] - center) @ axes
        return not np.any(np.all(np.abs(local) <= inflated, axis=1))

    def path_clear(self, joints, pickup=False):
        if not self.clear(joints[0], pickup):
            return False
        for start, end in zip(joints, joints[1:]):
            steps = max(1, int(np.ceil(np.abs(end-start) @ REACH / (2*SAMPLE_MARGIN))))
            for q in np.linspace(start, end, steps+1)[1:]:
                if not self.clear(q, pickup):
                    return False
        return True
