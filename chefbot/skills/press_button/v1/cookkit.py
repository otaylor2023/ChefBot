"""The cooking skills' shared kit (press_button, grasp_cup, pour, set_down, stir, sieve_dump): the hand's numbers,
poses, moves, contact, and finding things with Grounding DINO + SAM + depth.

THE ORIGINAL IS chefbot/skills/_cooking/cookkit.py. Each skill folder holds a copy (a sandboxed skill reads only its
own folder); tests/test_cooking_skills.py fails if a copy differs. Change the original, then
`python -m chefbot.skills._cooking.sync` copies it out.

Arm only: the agent parks the base first (go_to), and these skills never move it. Positions are in odom (the frame
the cameras' cam_to_odom and flange_pose_odom share); moves put them in the arm's root frame from where the base
stands (it holds still). Standard library, numpy, scipy only (the skill sandbox's env/skill).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# -- the hand (robots/tidybot_fr3 robot.yaml: the stock Franka Hand fingers on the 27.25 mm camera holder) ------------
PADS = 0.1301  # the pads' middle, out from the flange along its z (the pads span 0.1216-0.1386)
TIPS = 0.1395  # the fingertips
PAD_HALF = 0.0085  # half the pads' length along the approach
OPEN_W = 0.078  # the fingers fully open (homed: 0.077-0.078 m on 2026-12-07)
CLOSE_ANGLE = np.pi / 4  # the fingers close along +45 deg in the flange's xy (pick_up/chefbot_v30_fr3, measured)
EMPTY_W = 0.004  # fingers closer than this after a grasp: nothing between them

MOVE_CAP = 300  # control steps (20 s) a move may take while it is still getting closer
HZ = 15.0  # control steps per second


# -- poses ---------------------------------------------------------------------------------------------------------------

def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def planar(x, y, yaw) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def hand_frame(approach, closing) -> np.ndarray:
    """The flange's rotation (3x3, odom) with its z along `approach` and the fingers closing along `closing` (made
    perpendicular to the approach). The fingers close along CLOSE_ANGLE in the flange's xy, so x and y are turned from
    the closing direction by that much."""
    z = unit(approach)
    u = unit(np.asarray(closing, float) - np.dot(closing, z) * z)
    v = np.cross(z, u)
    c, s = np.cos(CLOSE_ANGLE), np.sin(CLOSE_ANGLE)
    x = c * u - s * v
    y = s * u + c * v
    return np.column_stack([x, y, z])


def closing_dir(R) -> np.ndarray:
    """The direction the fingers close along (odom) for a flange rotation R."""
    return R @ np.array([np.cos(CLOSE_ANGLE), np.sin(CLOSE_ANGLE), 0.0])


def pose(R, p) -> np.ndarray:
    F = np.eye(4)
    F[:3, :3] = R
    F[:3, 3] = p
    return F


def flange_for(R, point, along=PADS) -> np.ndarray:
    """The flange pose putting the point `along` out from it (the pads' middle, by default) at `point`."""
    return pose(R, np.asarray(point, float) - along * R[:, 2])


def down_frame(closing) -> np.ndarray:
    """Hand pointing straight down, the fingers closing along `closing` (horizontal)."""
    return hand_frame([0.0, 0.0, -1.0], closing)


def turn(axis, angle) -> np.ndarray:
    return Rotation.from_rotvec(unit(axis) * angle).as_matrix()


def near_turn(robot, R) -> np.ndarray:
    """R, or R turned half a turn about its approach (the same grasp: the fingers are symmetric), whichever is nearer
    the hand's rotation now: the wrist doesn't spin 180 deg on the way. Only for an empty hand's targets (a held
    object would turn with it)."""
    now = flange(robot)[:3, :3]
    flip = R @ np.diag([-1.0, -1.0, 1.0])
    return R if np.trace(now.T @ R) >= np.trace(now.T @ flip) else flip


# -- moving (arm only) ---------------------------------------------------------------------------------------------------

def _root_inv(robot) -> np.ndarray:
    return np.linalg.inv(planar(*robot.proprio()["base_pose_odom"]))


def _arm_row(inv, F, g) -> list:
    G = inv @ F
    qx, qy, qz, qw = Rotation.from_matrix(G[:3, :3]).as_quat()
    return [*G[:3, 3], qw, qx, qy, qz, float(g)]


def flange(robot) -> np.ndarray:
    return np.array(robot.proprio()["flange_pose_odom"])


def gripper_now(robot) -> float:
    """The gripper column that keeps the hand as it is (1 after a grasp, 0 after a move)."""
    return 1.0 if robot.proprio().get("gripper_closed_cmd") else 0.0


def move(robot, F, g=None, tol_m=0.003, tol_rad=0.05, cap=MOVE_CAP, label="move") -> dict:
    """The flange to F (odom): until it is there, stops getting closer, or `cap` steps. Returns the proprio, plus
    "reached" (within 1 cm and ~6 deg)."""
    g = gripper_now(robot) if g is None else g
    inv = _root_inv(robot)
    row = _arm_row(inv, F, g)
    r = robot.act_arm([row] * 10)
    left, prev, stalled = cap - 10, None, 0
    while left > 0:
        e = r["steps"][-1]
        if e["pos_error_m"] < tol_m and e["rot_error_rad"] < tol_rad:
            break
        score = e["pos_error_m"] + 0.1 * e["rot_error_rad"]
        stalled = stalled + 1 if prev is not None and prev - score < 0.0005 else 0
        if stalled >= 4:
            break
        prev = score
        r = robot.act_arm([row] * min(5, left))
        left -= 5
    p = r["proprio"]
    at = np.array(p["flange_pose_odom"])
    off = float(np.linalg.norm(at[:3, 3] - F[:3, 3]))
    rot = float(Rotation.from_matrix(at[:3, :3].T @ F[:3, :3]).magnitude())
    p["reached"] = off < 0.01 and rot < 0.1
    robot.log(label, np.round(F[:3, 3], 4).tolist(), "off_m", round(off, 4), "rot_rad", round(rot, 3))
    return p


def follow(robot, poses, g=None, settle=True) -> dict:
    """Stream a path: one pose per control step (each a 4x4 in odom), then settle on the last. The arm takes a
    clipped step toward each, so a path faster than the speed profile lags behind it (and catches up at the end)."""
    g = gripper_now(robot) if g is None else g
    inv = _root_inv(robot)
    rows = [_arm_row(inv, F, g) for F in poses]
    r = None
    for i in range(0, len(rows), 600):
        r = robot.act_arm(rows[i:i + 600])
    if settle:
        return move(robot, poses[-1], g, label="follow_end")
    return r["proprio"]


def hold(robot, seconds, g=None) -> dict:
    """Hold the arm where it was commanded for `seconds` (the gripper as it is)."""
    p = robot.proprio()
    q = p.get("arm_q_cmd") or p["arm_q"]
    g = gripper_now(robot) if g is None else g
    n = max(1, int(round(seconds * HZ)))
    return robot.act_joints([list(map(float, q)) + [g]] * n)["proprio"]


def drive_base(robot, x, y, yaw, speed_mps=0.06, label="drive") -> dict:
    """The base to (x, y, yaw) in odom, base only (the arm's joints held: what the hand holds rides along), and
    settled within 1 cm. Not for arm-only skills (act_base is refused there)."""
    p = robot.proprio()
    b0 = np.array(p["base_pose_odom"], float)
    goal = np.array([x, y, yaw], float)
    dist = float(np.linalg.norm(goal[:2] - b0[:2]))
    dyaw = float((goal[2] - b0[2] + np.pi) % (2 * np.pi) - np.pi)
    if dist < 0.005 and abs(dyaw) < 0.01:
        return p
    n = int(max(1.5, dist / speed_mps, abs(dyaw) / 0.2) * HZ) + 1
    rows = [[b0[0] + t * (goal[0] - b0[0]), b0[1] + t * (goal[1] - b0[1]), b0[2] + t * dyaw] for t in np.linspace(0, 1, n)[1:]]
    p = robot.act_base(rows + [rows[-1]] * 8)["proprio"]
    for _ in range(6):
        if np.linalg.norm(np.array(p["base_pose_odom"])[:2] - goal[:2]) <= 0.01:
            break
        p = robot.act_base([rows[-1]] * 4)["proprio"]
    robot.log(label, "moved_m", round(dist, 3), "turned_deg", round(float(np.rad2deg(dyaw)), 1), "off_m",
              round(float(np.linalg.norm(np.array(p["base_pose_odom"])[:2] - goal[:2])), 3))
    return p


def base_sideways_to(robot, point, left_m=0.0, max_m=0.6, label="drive") -> dict:
    """Slide the base along its own left/right (not forward: in front of a counter it stays as far off it as it
    stands) so `point` (odom) ends up left_m to its left. At most max_m."""
    b = np.array(robot.proprio()["base_pose_odom"], float)
    left = np.array([-np.sin(b[2]), np.cos(b[2])])
    d = float(np.dot(np.asarray(point, float)[:2] - b[:2], left)) - left_m
    d = float(np.clip(d, -max_m, max_m))
    return drive_base(robot, b[0] + d * left[0], b[1] + d * left[1], b[2], label=label)


def park_for(robot, point=None, root_xy=None, reach_m=0.5, label="park") -> dict:
    """Park the base to grab something: turned to face it, with it reach_m straight ahead of the arm, so the arm
    reaches straight out to it (not stretched, low, or twisted to the side, its elbow and forearm kept off the counter).
    The thing: `point` (odom, this program's) or `root_xy` (forward, left from the arm's base now: ./robot point's
    root_xyz_m, good until the base moves). Base only: the arm's joints held, the hand riding along (lift it clear first
    if it's low by something). The map's guard stops the base short of a counter: then the thing is farther than
    reach_m. Farther back (0.6-0.7) when the arm would come in low or level by the counter. Returns the proprio plus
    "reach_m" (straight ahead of the arm, now) and "aside_m" (left of straight ahead)."""
    p = robot.proprio()
    b = np.array(p["base_pose_odom"], float)
    if point is None:
        if root_xy is None:
            raise ValueError("park_for: point (odom) or root_xy (from the arm)")
        point = (planar(*b) @ np.r_[float(root_xy[0]), float(root_xy[1]), 0.0, 1.0])[:3]
    pt = np.asarray(point, float)[:2]
    d = pt - b[:2]
    if np.linalg.norm(d) < 1e-6:
        raise ValueError("park_for: the thing is at the arm's base")
    yaw = float(np.arctan2(d[1], d[0]))
    goal = pt - reach_m * np.array([np.cos(yaw), np.sin(yaw)])
    p = drive_base(robot, float(goal[0]), float(goal[1]), yaw, label=label)
    rel = np.linalg.inv(planar(*p["base_pose_odom"])) @ np.r_[pt, 0.0, 1.0]
    p["reach_m"], p["aside_m"] = round(float(rel[0]), 3), round(float(rel[1]), 3)
    robot.log(label, "reach_m", p["reach_m"], "aside_m", p["aside_m"])
    return p


def lerp_poses(A, B, n) -> list:
    """n poses from A to B: positions straight, rotations slerped."""
    ra = Rotation.from_matrix(A[:3, :3])
    rel = (ra.inv() * Rotation.from_matrix(B[:3, :3])).as_rotvec()
    out = []
    for t in np.linspace(0, 1, max(2, n))[1:]:
        out.append(pose((ra * Rotation.from_rotvec(t * rel)).as_matrix(), (1 - t) * A[:3, 3] + t * B[:3, 3]))
    return out


def lift(robot, dz, g=None, label="lift") -> dict:
    F = flange(robot)
    F[2, 3] += dz
    return move(robot, F, g, label=label)


def wait_gripper(robot, timeout_s=4.0) -> dict:
    """Hold the arm until the gripper's last command has finished (its status not busy), at most timeout_s."""
    p = robot.proprio()
    for _ in range(int(timeout_s * HZ / 3)):
        st = p.get("gripper_status") or {}
        if st and not st.get("busy"):
            break
        p = hold(robot, 3 / HZ)
    return p


def grasp(robot, force_n=40.0, speed=0.05) -> dict:
    robot.gripper_grasp(force_n, speed)
    p = wait_gripper(robot)
    robot.log("grasp", "width", round(p["gripper_width_m"], 4), "status", p.get("gripper_status"))
    return p


def open_hand(robot, width=OPEN_W, speed=0.05) -> dict:
    robot.gripper_move(width, speed)
    return wait_gripper(robot)


# -- contact -------------------------------------------------------------------------------------------------------------

def force(robot):
    """(proprio, the external force on the hand in odom [fx, fy, fz]) from the arm's own estimate, or (p, None)."""
    p = robot.proprio()
    w = p.get("ee_wrench_odom")
    return p, (None if w is None else np.asarray(w[:3], dtype=float))


def baseline_force(robot, n=5):
    fs = []
    for _ in range(n):
        hold(robot, 1 / HZ)
        _, f = force(robot)
        if f is not None:
            fs.append(f)
    return np.mean(fs, axis=0) if fs else None


def press_along(robot, direction, max_travel_m, force_n, step_m=0.003, g=None, label="press"):
    """Move the flange along `direction` (odom, unit) in small steps until the hand meets something: the force estimate
    against the motion past `force_n`, or (no estimate, or as well) the arm held back by over 6 mm from where it was
    sent. At most max_travel_m. Returns (proprio, travelled_m, how: "force" | "blocked" | "travel")."""
    d = unit(direction)
    F0 = flange(robot)
    base = baseline_force(robot)
    g = gripper_now(robot) if g is None else g
    inv = _root_inv(robot)
    travelled = 0.0
    p = robot.proprio()
    while travelled < max_travel_m:
        travelled = min(max_travel_m, travelled + step_m)
        T = F0.copy()
        T[:3, 3] = F0[:3, 3] + travelled * d
        r = robot.act_arm([_arm_row(inv, T, g)] * 2)
        p = r["proprio"]
        at = np.array(p["flange_pose_odom"])[:3, 3]
        behind = float(np.dot(T[:3, 3] - at, d))
        _, f = force(robot)
        push = None if (f is None or base is None) else float(-np.dot(f - base, d))  # the force against the motion
        if push is not None and push > force_n:
            robot.log(label, "contact by force", round(push, 1), "N after", round(travelled, 4), "m")
            return p, travelled, "force"
        if behind > 0.006:
            robot.log(label, "contact: the arm held back", round(behind, 4), "m after", round(travelled, 4), "m",
                      "force", None if push is None else round(push, 1))
            return p, travelled, "blocked"
    robot.log(label, "no contact in", max_travel_m, "m")
    return p, travelled, "travel"


# -- seeing --------------------------------------------------------------------------------------------------------------

def cloud(cam) -> np.ndarray:
    """(H, W, 3) points in odom for each pixel (zeros where no depth)."""
    d = cam["depth"]
    v, u = np.indices(d.shape)
    K = cam["K"]
    q = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)
    T = cam["cam_to_odom"]
    return q @ T[:3, :3].T + T[:3, 3]


def pixel_ray(cam, u, v):
    """(origin, direction) in odom of the ray through pixel (u, v)."""
    K, T = cam["K"], cam["cam_to_odom"]
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    return T[:3, 3].copy(), unit(T[:3, :3] @ d)


def fit_plane(pts):
    """(normal (up-facing), point) of the plane through pts, robust to a few outliers (two passes)."""
    c = np.median(pts, axis=0)
    for _ in range(2):
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        n = vt[-1]
        n = n if n[2] >= 0 else -n
        d = np.abs((pts - c) @ n)
        keep = d < max(0.004, np.percentile(d, 80))
        c = pts[keep].mean(0)
        pts = pts[keep]
    return n, c


def fit_circle_xy(pts):
    """(center xy, radius, rms) of a circle through pts' xy (Kasa)."""
    A = np.column_stack([2 * pts[:, :2], np.ones(len(pts))])
    a, b, c = np.linalg.lstsq(A, (pts[:, :2] ** 2).sum(1), rcond=None)[0]
    r = float(np.sqrt(max(c + a * a + b * b, 0.0)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(pts[:, :2] - [a, b], axis=1) - r) ** 2)))
    return np.array([a, b]), r, rms


def fit_line(pts):
    """(center, unit axis) of the points' main direction (PCA), the axis made horizontal-first."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, unit(vt[0])


def look(robot, cameras=("wrist", "pole"), tag="look") -> dict:
    obs = robot.observe(list(cameras))
    for name, cam in obs["cameras"].items():
        robot.save_image(f"{tag}_{name}", cam["rgb"])
    return obs


def find(robot, query, obs=None, cameras=("wrist", "pole"), threshold=0.25, near_hand_m=0.10, max_depth_m=2.0,
         tag=None, near_xy=None, all_candidates=False):
    """Find `query` (a few words) in each camera that sees it: Grounding DINO's best box, SAM's mask, the depth under
    it, put in odom. Points nearer the hand than near_hand_m are left out (the fingers, what they hold). Returns the
    finds, best first ({camera, score, box, points (N x 3), center, top, bottom, distance, cam, mask}): the wrist's
    first when it is within 0.6 m (its depth is good up close), else by score. near_xy: of each camera's top 3 boxes,
    the one whose points are nearest this point (odom xy), not the best scored (the pot holding the sieve, not the
    skillet Grounding DINO also calls a pot)."""
    obs = look(robot, cameras, tag or "find") if obs is None else obs
    hand = np.array(obs["proprio"]["flange_pose_odom"])
    tips = hand[:3, 3] + PADS * hand[:3, 2]
    out = []
    for name in cameras:
        cam = obs["cameras"].get(name)
        if cam is None or cam.get("depth") is None:
            continue
        dets = robot.detect(cam["rgb"], [query], model="grounding-dino", threshold=threshold)
        dets.sort(key=lambda d: d["score"], reverse=True)
        robot.log("find", query, name, [(round(d["score"], 2), [int(v) for v in d["box"]]) for d in dets[:3]])
        if not dets:
            continue
        xyz = cloud(cam)
        best = None
        for det in dets[:3] if near_xy is not None or all_candidates else dets[:1]:
            mask = robot.segment(cam["rgb"], boxes=[det["box"]])[0]
            ok = mask & (cam["depth"] > 0.05) & (cam["depth"] < max_depth_m)
            pts = xyz[ok]
            if len(pts):
                pts = pts[np.minimum(np.linalg.norm(pts - hand[:3, 3], axis=1), np.linalg.norm(pts - tips, axis=1)) > near_hand_m]
            if len(pts) < 40:
                robot.log("find", query, name, "too few depth points", len(pts))
                continue
            f = {"camera": name, "score": float(det["score"]), "box": [float(v) for v in det["box"]],
                 "points": pts, "center": np.median(pts, axis=0), "top": float(np.percentile(pts[:, 2], 97)),
                 "bottom": float(np.percentile(pts[:, 2], 3)), "distance": float(np.median(cam["depth"][ok])),
                 "cam": cam, "mask": mask}
            if all_candidates:
                out.append(f)
                continue
            off = 0.0 if near_xy is None else float(np.linalg.norm(f["center"][:2] - np.asarray(near_xy)[:2]))
            if best is None or off < best[0]:
                best = (off, f)
        if best is not None:
            out.append(best[1])
    out.sort(key=lambda f: (not (f["camera"] == "wrist" and f["distance"] < 0.6), -f["score"]))
    return out


def survey(robot, forward_m=0.25, height_m=1.0, pitch_deg=60.0, g=None, label="survey") -> dict:
    """The hand up and back over the robot's front, the wrist camera looking forward and down at the counter or cooktop
    in front (pitch_deg below level; it looks at the cooktop ~0.5 m ahead): from the ready pose the wrist camera sees
    only the floor at the counter's foot and the arm hides the cooktop from the pole camera. In the base's frame
    (forward_m ahead of its centre, height_m up). Returns the observation from there (wrist and pole)."""
    base = planar(*robot.proprio()["base_pose_odom"])
    a = np.deg2rad(pitch_deg)
    fwd, left = base[:3, 0], base[:3, 1]
    approach = np.cos(a) * fwd + np.array([0.0, 0.0, -np.sin(a)])
    R = hand_frame(approach, left)
    p = base[:3, 3] + forward_m * fwd + [0.0, 0.0, height_m]
    move(robot, pose(near_turn(robot, R), p), g, label=label)
    return look(robot, ("wrist", "pole"), tag=label)


def view_from_above(robot, point, view_m=0.45, g=None, label="close_view") -> dict:
    """Move the hand (pointing down, turned as it is) so the wrist camera is view_m above `point`, looking down."""
    obs = robot.observe(["wrist"])
    F = np.array(obs["proprio"]["flange_pose_odom"])
    cam_in_flange = np.linalg.inv(F) @ obs["cameras"]["wrist"]["cam_to_odom"]
    x = np.array(F[:3, 0])
    x[2] = 0.0
    x = unit(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    V = pose(np.column_stack([x, np.cross(z, x), z]), np.zeros(3))
    C = V @ cam_in_flange  # the camera, the flange at the origin
    V[:3, 3] = np.asarray(point, float) + [0.0, 0.0, view_m] - C[:3, 3]
    up = F.copy()
    up[2, 3] = max(up[2, 3], V[2, 3])
    move(robot, up, g, label=label + "_up")
    return move(robot, V, g, label=label)


def find_container(robot, query, obs=None, cameras=("wrist", "pole"), tag=None, close=False, view_m=0.45,
                   near_xy=None) -> dict | None:
    """A round open container (pan, pot, bowl, cup) in view: its rim's center (odom, at the rim's height), radius,
    top, and the camera that saw it. None if not seen. close=True: if the wrist camera didn't see it from within
    0.6 m looking down on it, the hand first goes to look down on it from view_m above, and it is measured again from there (the pole
    camera, ~0.8 m off, sees a pot's near side only: its rim circle can be 5 cm off)."""
    if close:
        first = find_container(robot, query, obs, cameras, tag=tag, near_xy=near_xy)
        if first is None or (first["camera"] == "wrist" and first["distance"] < 0.6 and first["from_above"]):
            return first
        p = view_from_above(robot, first["center"], view_m)
        if not p["reached"]:
            robot.log("container", query, "the close view not reached: the far view's measure stands")
            return first
        again = find_container(robot, query, None, ("wrist",), tag=(tag or "container") + "_close", near_xy=near_xy)
        return again if again is not None else first
    finds = find(robot, query, obs, cameras, tag=tag, near_xy=near_xy)
    if not finds:
        return None
    rim = container_geometry(finds[0])
    robot.log("container", query, rim)
    return rim


def container_geometry(f):
    """Estimate a detected vessel's rim from its segmented depth points."""
    pts, top = f["points"], f["top"]
    rim = pts[pts[:, 2] > top - 0.015]
    center, radius = np.median(pts[:, :2], axis=0), None
    if len(rim) >= 30:
        c, r, rms = fit_circle_xy(rim)
        # (a wide pan seen from one side: its points' median is well off its centre, but inside its circle)
        if 0.03 < r < 0.25 and rms < 0.25 * r and np.linalg.norm(c - center) < r:
            center, radius = c, r
    if radius is None:  # half the points' spread across
        spread = np.percentile(pts[:, :2], 95, axis=0) - np.percentile(pts[:, :2], 5, axis=0)
        radius = float(max(spread) / 2)
    return {"camera": f["camera"], "center": [float(center[0]), float(center[1]), top], "radius": float(radius),
           "top": top, "bottom": f["bottom"], "distance": f["distance"], "score": f["score"],
           "from_above": bool(f["cam"]["cam_to_odom"][2, 2] < -0.9)}  # looking within ~25 deg of straight down


def find_pan(robot, query, obs=None):
    """Fit the pan body after removing the narrow handle from its mask."""
    import cv2
    finds = find(robot, query, obs)
    for f in finds:
        mask = f["mask"].astype(np.uint8)
        radius_px = cv2.distanceTransform(mask, cv2.DIST_L2, 5).max()
        size = max(3, 2 * int(.45 * radius_px) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        body = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cam = f["cam"]
        # Keep the depth and near-hand exclusions already applied by find().
        to_camera = np.linalg.inv(cam["cam_to_odom"])
        pts = f["points"]
        projected = (pts @ to_camera[:3, :3].T + to_camera[:3, 3]) @ cam["K"].T
        uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(int)
        inside = body[uv[:, 1], uv[:, 0]].astype(bool)
        pts = pts[inside]
        if len(pts) >= 40:
            return container_geometry(dict(f, points=pts, top=np.percentile(pts[:, 2], 97),
                                           bottom=np.percentile(pts[:, 2], 3)))
    return None


def surface_below(robot, xy, obs=None, cameras=("wrist", "pole"), radius_m=0.15, exclude_r=0.0):
    """The height (odom z) of the flat surface around xy: the depth points within radius_m of it (and farther than
    exclude_r: not the object standing there), below the hand. None if too few points."""
    obs = robot.observe(list(cameras)) if obs is None else obs
    hand = np.array(obs["proprio"]["flange_pose_odom"])[:3, 3]
    best = None
    for name in cameras:
        cam = obs["cameras"].get(name)
        if cam is None or cam.get("depth") is None:
            continue
        xyz = cloud(cam)[cam["depth"] > 0.05]
        dist = np.linalg.norm(xyz[:, :2] - np.asarray(xy)[:2], axis=1)
        near = xyz[(dist < radius_m) & (dist > exclude_r) & (xyz[:, 2] < hand[2] - 0.05)]
        if len(near) < 100:
            continue
        z = float(np.percentile(near[:, 2], 30))
        flat = near[np.abs(near[:, 2] - z) < 0.01]
        if len(flat) > 60 and (best is None or len(flat) > best[1]):
            best = (float(np.median(flat[:, 2])), len(flat))
    return None if best is None else best[0]


# -- looking over a counter or cooktop, and pointing with Gemini ----------------------------------------------------------

GEMINI = "gemini-robotics-er-2-preview"


def view_pose(robot, target_xy=None, yaw_deg=0.0, forward_m=0.10, height_m=0.80, pitch_deg=45.0):
    """A looking pose near the ready height (not the arm stretched up): the hand forward_m ahead of the arm and height_m
    up (the arm's base frame), the wrist camera pitched pitch_deg below level and turned yaw_deg left of the robot's
    heading, or toward target_xy (odom) when given."""
    base = planar(*robot.proprio()["base_pose_odom"])
    p = base[:3, 3] + forward_m * base[:3, 0] + [0.0, 0.0, height_m]
    if target_xy is not None:
        d = np.asarray(target_xy, float)[:2] - p[:2]
        yaw = np.arctan2(d[1], d[0])
    else:
        yaw = np.arctan2(base[1, 0], base[0, 0]) + np.deg2rad(yaw_deg)
    a = np.deg2rad(pitch_deg)
    approach = np.array([np.cos(a) * np.cos(yaw), np.cos(a) * np.sin(yaw), -np.sin(a)])
    R = near_turn(robot, hand_frame(approach, [-np.sin(yaw), np.cos(yaw), 0.0]))
    return pose(R, p)


def scan(robot, yaws_deg=(40.0, 0.0, -40.0), g=None, tag="scan", **view) -> list:
    """Photos across what's in front (a cooktop, a counter): the wrist camera from view_pose at each yaw (left, ahead,
    right), the pole camera once. Returns the observations (each with its wrist camera; the first also the pole's)."""
    out = []
    for i, yd in enumerate(yaws_deg):
        move(robot, view_pose(robot, yaw_deg=yd, **view), g, label=f"{tag}{i}")
        out.append(look(robot, ("wrist", "pole") if i == 0 else ("wrist",), tag=f"{tag}{i}"))
    return out


def point3d(cam, u, v, r=6):
    """The median odom point of the depth within r pixels of (u, v), or None."""
    d = np.asarray(cam["depth"], float)
    h, w = d.shape
    v0, v1, u0, u1 = max(0, int(v) - r), min(h, int(v) + r + 1), max(0, int(u) - r), min(w, int(u) + r + 1)
    sub = d[v0:v1, u0:u1]
    ok = (sub > 0.05) & (sub < 2.0)
    if ok.sum() < 5:
        return None
    vv, uu = np.mgrid[v0:v1, u0:u1]
    K = np.asarray(cam["K"])
    q = np.stack([(uu[ok] - K[0, 2]) * sub[ok] / K[0, 0], (vv[ok] - K[1, 2]) * sub[ok] / K[1, 1], sub[ok]], 1)
    T = np.asarray(cam["cam_to_odom"])
    return np.median(q @ T[:3, :3].T + T[:3, 3], axis=0)


def gemini_points(robot, cam, things: dict) -> dict:
    """Gemini points at each named thing in the camera's image (things: key -> what it is, in words): key -> its odom
    point (the depth there), or None where it isn't seen or has no depth."""
    import json

    props = {k: {"type": "object", "properties": {"found": {"type": "boolean"},
                                                  "point": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["found"]} for k in things}
    prompt = ("Point to each of these in the image, as [y, x] integers normalized 0 to 1000 (y top to bottom first, x "
              "left to right second); found: false if it isn't in the image. Be precise; don't confuse one for another.\n"
              + "\n".join(f"- {k}: {v}" for k, v in things.items()))
    r = robot.llm(GEMINI, prompt, [cam["rgb"]], max_output_tokens=800, thinking_budget=0, temperature=0.0,
                  response_schema={"type": "object", "properties": props, "required": list(things)})
    robot.log("gemini", round(r.get("latency_s", 0), 1), "s")
    try:
        a = json.loads(r["text"])
    except (ValueError, TypeError):
        return {k: None for k in things}
    h, w = cam["rgb"].shape[:2]
    out = {}
    for k in things:
        e = a.get(k) or {}
        pt = e.get("point")
        if not e.get("found") or not isinstance(pt, list) or len(pt) != 2:
            out[k] = None
            continue
        u, v = pt[1] * w / 1000.0, pt[0] * h / 1000.0
        out[k] = point3d(cam, u, v)
        if out[k] is None:  # a thin thing (a handle's end): the nearest depth within 15 px
            out[k] = point3d(cam, u, v, r=15)
        robot.log("  ", k, "pixel", int(u), int(v), "->", None if out[k] is None else np.round(out[k], 3).tolist())
    return out


def gemini_points_over(robot, observations, things: dict, camera="wrist", max_spread_m=0.06) -> dict:
    """gemini_points over several photos: each thing's median point over those that saw it (and agree within
    max_spread_m of that median), or None."""
    seen = {k: [] for k in things}
    for obs in observations:
        cam = obs["cameras"].get(camera)
        if cam is None or cam.get("depth") is None:
            continue
        for k, p in gemini_points(robot, cam, things).items():
            if p is not None:
                seen[k].append(p)
    out = {}
    for k, ps in seen.items():
        if not ps:
            out[k] = None
            continue
        ps = np.array(ps)
        m = np.median(ps, axis=0)
        keep = ps[np.linalg.norm(ps[:, :2] - m[:2], axis=1) < max_spread_m]
        out[k] = np.median(keep, axis=0) if len(keep) else m
        robot.log("seen", k, len(ps), "times; at", np.round(out[k], 3).tolist())
    return out
