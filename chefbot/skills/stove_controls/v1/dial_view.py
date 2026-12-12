"""Read the angle of a raised knob grip relative to the fixed stove fascia."""
import cv2
import numpy as np


def dominant_angle(vectors, mask):
    selected = vectors[mask]
    if len(selected) < 2:
        return None
    lengths = np.linalg.norm(selected, axis=1)
    angles = np.degrees(np.arctan2(selected[:, 1], selected[:, 0])) % 180
    differences = (angles[:, None] - angles + 90) % 180 - 90
    clusters = np.abs(differences) < 5
    group = clusters[np.argmax(clusters @ lengths)]
    if group.sum() < 2:
        return None
    mean = np.sum(lengths[group] * np.exp(2j * np.radians(angles[group])))
    return float(np.degrees(np.angle(mean)) / 2 % 180)


def relative_angle(rgb, center, radius):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    lines = lines.reshape(-1, 4)
    mid = (lines[:, :2] + lines[:, 2:]) / 2
    vectors = lines[:, 2:] - lines[:, :2]
    length = np.linalg.norm(vectors, axis=1)
    grip = dominant_angle(vectors, (np.linalg.norm(mid-center, axis=1) < .78*radius) & (length > .4*radius))
    h, w = gray.shape
    tilt = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    panel = dominant_angle(vectors, (mid[:, 1] > h/6) & (mid[:, 1] < h/2)
                           & (length > .148*w) & (np.abs((tilt+90)%180-90) < 35))
    return None if grip is None or panel is None else (grip-panel) % 180


def observe_angle(observation, knob):
    cam = observation["cameras"]["wrist"]
    point = np.linalg.solve(cam["cam_to_odom"], np.r_[knob, 1.])
    if point[2] < .05:
        return None
    pixel = cam["K"] @ point[:3]
    center = pixel[:2]/point[2]
    radius = .022 * cam["K"][0, 0] / point[2]
    return relative_angle(cam["rgb"], center, radius)
