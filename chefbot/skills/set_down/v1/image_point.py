"""Resolve a selected camera ray against a horizontal support patch seen by either RGB-D camera."""
import numpy as np

import cookkit as K


def intersect(origin, direction, z):
    if direction[2] >= -0.025:
        return None
    distance = (z - origin[2]) / direction[2]
    if distance <= 0 or distance * np.linalg.norm(direction) > 2.:
        return None
    return origin + distance * direction


def placement_center(reply, cameras, hand_z, radius, expected_z=None):
    origin, ray = (np.asarray(reply[key], dtype=float) for key in ("origin", "direction"))
    clouds = []
    for cam in cameras.values():
        depth = cam.get("depth")
        if depth is not None:
            xyz = K.cloud(cam)[::2, ::2]
            clouds.append(xyz[(depth[::2, ::2] > .05) & np.isfinite(xyz).all(axis=2)])
    if not clouds:
        return None
    points = np.concatenate(clouds)
    depth = reply.get("depth_m")
    if depth is not None:
        seed = (origin + depth * ray)[2]
        if expected_z is not None and abs(seed - expected_z) > .035:
            return None
    elif expected_z is not None:
        seed = expected_z
    else:
        return None
    center = intersect(origin, ray, seed)
    if center is None or center[2] >= hand_z - .025:
        return None
    for _ in range(2):
        around = points[np.linalg.norm(points[:, :2] - center[:2], axis=1) < radius + .012]
        flat = around[np.abs(around[:, 2] - center[2]) < .012]
        if len(flat) < 30:
            return None
        center = intersect(origin, ray, float(np.median(flat[:, 2])))
        if center is None:
            return None
    # Require support across the bowl's base and reject a raised object in the landing patch.
    delta = flat[:, :2] - center[:2]
    outer = delta[np.linalg.norm(delta, axis=1) > radius * .6]
    sectors, _ = np.histogram(np.arctan2(outer[:, 1], outer[:, 0]), bins=8, range=(-np.pi, np.pi))
    if np.any(sectors < 2) or np.count_nonzero(around[:, 2] > center[2] + .018) >= 8:
        return None
    return center
