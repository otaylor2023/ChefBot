"""(gemini_ready_v1: from the ready position, no HAND_DOWN home; see skill.yaml changed.)
A basic top-down pick: one wrist RGB-D frame, Gemini Robotics-ER points at the object, the depth around the point
gives where it is and how tall, then above it, down, grasp, up.

  0. the arm home (its ready pose: the hand pointing down, the object in the wrist camera's view), by its joints
  1. open the gripper; one wrist frame
  2. Gemini points at the object (x, y normalized 0..1000)
  3. the depth there, through the camera's pose: the point in odom; around it, the surface it stands on (the most
     common height in a ring 7-15 cm out) and its top; its middle from the points above that surface near it
  4. the fingertip pads' center to its top less half its height (at most 2.5 cm in, at least 1.5 cm above the
     surface), the hand as it is (pointing down, the fingers closing as they do now)
  5. 10 cm above it, then down, a pause for the arm to settle, the grasp, 5 cm up, a pause
  6. held if the fingers stopped on something (not closed on nothing, not still open)
"""

import json
import math

import numpy as np

MODEL = "gemini-robotics-er-2-preview"
PAD = 0.13065  # m along the flange's z: the fingertip pads' center (the Franka Hand's 0.1034 on the 27.25 mm holder)
SPEED = 0.02  # m/s along a move
HZ = 15.0
HOME = (0.0, -0.75, 0.0, -2.16, 0.0, 1.41, 0.785)  # the FR3's ready pose: the hand pointing down
HOME_SPEED = 0.3  # rad/s, the fastest joint
# The hand pointing straight down, its fingers as at HAND_DOWN (interface/workspace.py), in the root frame: the flange's
# rotation there (tidybot_fr3's kinematics, 2026-11-19). Taken on the way above the object, away from the pole.
R_DOWN = np.array([[0.70739, -0.70683, 0.0], [-0.70683, -0.70739, 0.0], [0.0, 0.0, -1.0]])
TIPS = 0.148  # m: the fingertips' ends from the flange (onboard/calibration/tcp.py touch, 2026-11-06)
TIPS_CLEAR = 0.004  # m: the fingertips' ends kept this far above the surface
# The fingers' closing direction at R_DOWN, in the root frame. The hand turns about the vertical so they close across
# the object's long axis (from its depth points), by the smaller turn (the closing axis has no front or back).
CLOSE_AT_DOWN = np.array([0.0, 1.0])  # the Franka Hand's fingers move along its y, the flange turned -45 deg: at
# R_DOWN that is the root's y (left / right). (An earlier [1, 0] came from a run whose turn the quaternion bug undid.)


def _quat_wxyz(R):
    """Rotation matrix -> [w, x, y, z], by the largest of w, x, y, z (Shepperd). gemini_v1's own lost the signs at
    180 deg (w = 0): every hand-straight-down pose is one, so the hand's turn about the vertical came out wrong
    (2026-11-19: two picks asked for turns 84 deg apart got the same, along a spoon's shaft)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    k = int(np.argmax([t, R[0, 0], R[1, 1], R[2, 2]]))
    if k == 0:
        w = math.sqrt(max(1.0 + t, 0.0)) / 2
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    elif k == 1:
        x = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0)) / 2
        w, y, z = (R[2, 1] - R[1, 2]) / (4 * x), (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)
    elif k == 2:
        y = math.sqrt(max(1.0 - R[0, 0] + R[1, 1] - R[2, 2], 0.0)) / 2
        w, x, z = (R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), (R[1, 2] + R[2, 1]) / (4 * y)
    else:
        z = math.sqrt(max(1.0 - R[0, 0] - R[1, 1] + R[2, 2], 0.0)) / 2
        w, x, y = (R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z)
    q = [float(w), float(x), float(y), float(z)]
    return q if q[0] >= 0 else [-v for v in q]


def _root_from_odom(p):
    """odom -> root (the arm base now): the base's planar pose in odom."""
    x, y, yaw = p["base_pose_odom"]
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:2, 3] = [x, y]
    return np.linalg.inv(T)


def _move(robot, F_from, F_to, gripper, hold=0, speed=None):
    """The flange from one pose to the other in a straight line (root frame), at `speed` (default SPEED), then `hold`
    steps there. (The host's speed profile still caps it.)"""
    d = float(np.linalg.norm(F_to[:3, 3] - F_from[:3, 3]))
    n = max(10, int(math.ceil(d / (speed or SPEED) * HZ)))
    q = _quat_wxyz(F_to[:3, :3])
    rows = [[*(F_from[:3, 3] + (F_to[:3, 3] - F_from[:3, 3]) * (k / n)).tolist(), *q, gripper] for k in range(1, n + 1)]
    rows += [[*F_to[:3, 3].tolist(), *q, gripper]] * hold
    return robot.act_arm(rows)


SCHEMA = {"type": "OBJECT", "properties": {"found": {"type": "BOOLEAN"}, "x": {"type": "INTEGER"}, "y": {"type": "INTEGER"}},
          "required": ["found"]}  # fmt: skip


def _parse(text):
    """{"found", "x", "y"} (0..1000), or Robotics-ER's own [{"point": [y, x], ...}]; None if neither."""
    t = text.strip().strip("`")
    if t.startswith("json"):
        t = t[4:]
    try:
        a = json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j < i:
            return None
        try:
            a = json.loads(t[i: j + 1])
        except json.JSONDecodeError:
            return None
    if isinstance(a, list):
        a = a[0] if a else {}
    if isinstance(a, dict) and isinstance(a.get("point"), list) and len(a["point"]) == 2:
        return {"found": True, "x": a["point"][1], "y": a["point"][0]}
    return a if isinstance(a, dict) else None


def _point(robot, rgb, obj):
    prompt = (f"Point to the {obj} in this image: a point on the middle of its top as seen here. Coordinates are "
              "integers normalized 0 to 1000, x left to right, y top to bottom. found: false if it isn't in the image.")
    r = robot.llm(MODEL, prompt, [rgb], max_output_tokens=512, thinking_budget=0, response_schema=SCHEMA, temperature=0.0)
    robot.log(f"gemini ({r['cost_usd']:.4f} USD, {r['latency_s']:.1f} s, {r.get('output_tokens')} tokens out): {r['text'].strip()[:400]!r}")
    a = _parse(r["text"])
    if a is None:
        raise ValueError(f"gemini's answer isn't a point: {r['text'][:200]!r}")
    if not a.get("found", True) or a.get("x") is None or a.get("y") is None:
        return None
    h, w = rgb.shape[:2]
    return float(a["x"]) * w / 1000.0, float(a["y"]) * h / 1000.0


def _cloud(cam, u, v, r):
    """Odom points of the depth pixels within r of (u, v)."""
    z = np.asarray(cam["depth"], dtype=float)
    h, w = z.shape
    v0, v1, u0, u1 = max(0, int(v) - r), min(h, int(v) + r + 1), max(0, int(u) - r), min(w, int(u) + r + 1)
    vv, uu = np.mgrid[v0:v1, u0:u1]
    d = z[v0:v1, u0:u1]
    ok = (d > 0.05) & (d < 2.0)
    K = np.asarray(cam["K"])
    x = (uu[ok] - K[0, 2]) * d[ok] / K[0, 0]
    y = (vv[ok] - K[1, 2]) * d[ok] / K[1, 1]
    P = np.stack([x, y, d[ok], np.ones_like(x)], 1)
    return (np.asarray(cam["cam_to_odom"]) @ P.T).T[:, :3]


def _marked(rgb, u, v):
    img = np.array(rgb, copy=True)
    h, w = img.shape[:2]
    for du in range(-12, 13):
        for t in (-1, 0, 1):
            for (a, b) in ((int(v) + t, int(u) + du), (int(v) + du, int(u) + t)):
                if 0 <= a < h and 0 <= b < w:
                    img[a, b] = (255, 0, 255)
    return img


def _home(robot):
    """The arm to HOME by its joints (a straight line in joint space), then a pause to settle."""
    q0 = np.array(robot.proprio()["arm_q"], dtype=float)
    q1 = np.array(HOME)
    far = float(np.abs(q1 - q0).max())
    if far < 0.01:
        return
    n = max(10, int(math.ceil(far / HOME_SPEED * HZ)))
    rows = [[*(q0 + (q1 - q0) * (k / n)).tolist(), 0.0] for k in range(1, n + 1)] + [[*q1.tolist(), 0.0]] * 15
    r = robot.act_joints(rows)
    for _ in range(6):  # the speed profile may move the joints slower than these rows: hold until it's there
        if r["steps"][-1]["pos_error_m"] < 0.01:
            break
        r = robot.act_joints([[*q1.tolist(), 0.0]] * 15)
    robot.log(f"home: {np.degrees(far):.0f} deg at most; within {np.degrees(r['steps'][-1]['pos_error_m']):.1f} deg of it")


def run(robot, object: str, force_n: float = 20.0, travel_mps: float = SPEED, descend_mps: float = SPEED,
        weigh_s: float = 0.0, put_back: bool = False, fast: bool = False):
    """travel_mps: to above the object and back up; descend_mps: the last 10 cm down. weigh_s > 0: hold still that long
    above the object before going down and again at the same spot after the grasp (the arm's force readings there,
    recorded on the robot, differ by the held object's weight). fast (2026-11-19 quick fixes): the gripper pre-opened to
    the object's width across the fingers + 2 cm and at 10 cm/s, the descent fast to 2.5 cm over the grasp then
    descend_mps, settling on stillness instead of a fixed second, the lift at 6 cm/s."""
    grip_mps = 0.1 if fast else 0.05
    # no _home: HAND_DOWN is 0.7 cm from the pole camera's keep-out on the real robot; start from the ready position
    robot.gripper_move(0.08, 0.05)
    obs = robot.observe(("wrist",))
    cam = obs["cameras"]["wrist"]
    rgb = cam["rgb"]
    robot.save_image("wrist", rgb)
    try:
        pt = _point(robot, rgb, object)
    except ValueError:
        try:  # 2026-11-19: once its answer came back cut off ('{"found": true,'): ask again
            pt = _point(robot, rgb, object)
        except ValueError as e:
            return {"ok": False, "reason": str(e)}
    if pt is None:
        return {"ok": False, "reason": f"gemini doesn't see a {object}"}
    u, v = pt
    robot.save_image("point", _marked(rgb, u, v))
    near = _cloud(cam, u, v, 4)
    if len(near) < 5:
        return {"ok": False, "reason": "no depth at the point", "point_px": [round(u), round(v)]}
    P = np.median(near, 0)  # the point on the object, in odom
    around = _cloud(cam, u, v, 120)
    flat = np.linalg.norm(around[:, :2] - P[:2], axis=1)
    # the surface it stands on: the most common height in a ring around it (not the object; not an edge's far side)
    ring = around[(flat > 0.07) & (flat < 0.15) & (around[:, 2] < P[2] + 0.005) & (around[:, 2] > P[2] - 0.40), 2]
    if len(ring) < 30:
        return {"ok": False, "reason": "can't see the surface around it", "point_px": [round(u), round(v)]}
    counts, edges = np.histogram(ring, bins=np.arange(ring.min(), ring.max() + 0.011, 0.01))
    k = int(np.argmax(counts))
    surface = float(np.median(ring[(ring >= edges[k]) & (ring <= edges[k + 1])]))
    body = around[(flat < 0.06) & (around[:, 2] > surface + 0.005)]  # 5 mm (was 1 cm: a spoon's shaft is ~7 mm, 2026-11-19)
    if len(body) < 10:
        return {"ok": False, "reason": f"nothing stands above the surface at the point ({P[2] - surface:.3f} m)", "point_px": [round(u), round(v)]}
    top = float(np.percentile(body[:, 2], 95))
    height = top - surface
    center = np.median(body[:, :2], 0)
    pad_z = max(surface + 0.015, top - min(0.025, height / 2), surface + TIPS_CLEAR + (TIPS - PAD))
    robot.log(f"point {np.round(P, 3).tolist()}; surface z {surface:.3f}, top {top:.3f} ({height * 100:.1f} cm tall), "
              f"middle {np.round(center, 3).tolist()}; pads to z {pad_z:.3f} (odom)")
    p = robot.proprio()
    to_root = _root_from_odom(p)
    F0 = np.array(p["flange_pose_root"])
    # the object's long axis in the plane: its points above the surface within 5 cm of the grasp point
    near_body = body[np.linalg.norm(body[:, :2] - center, axis=1) < 0.05][:, :2]
    turn = 0.0
    if len(near_body) >= 20:
        evals, evecs = np.linalg.eigh(np.cov((near_body - near_body.mean(0)).T))
        long_axis = evecs[:, 1]
        elong = float(np.sqrt(evals[1] / max(evals[0], 1e-12)))
        if elong > 1.5:  # clearly longer one way: close across it
            want = np.array([-long_axis[1], long_axis[0]])
            turn = math.atan2(want[1], want[0]) - math.atan2(CLOSE_AT_DOWN[1], CLOSE_AT_DOWN[0])
            turn = (turn + math.pi / 2) % math.pi - math.pi / 2  # the smaller turn, within +-90 deg
        robot.log(f"long axis {np.round(long_axis, 2).tolist()} (elongation {elong:.1f}); hand turned {math.degrees(turn):.0f} deg")
    c, s_ = math.cos(turn), math.sin(turn)
    R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN  # pointing down, turned about the vertical
    open_w = 0.08
    if fast and len(near_body) >= 20:
        closing_dir = np.array([math.cos(turn + math.pi / 2), math.sin(turn + math.pi / 2)])
        across = near_body @ closing_dir
        w_obj = float(np.percentile(across, 95) - np.percentile(across, 5))
        open_w = float(np.clip(w_obj + 0.02, 0.03, 0.08))
        robot.log(f"pre-shape: {w_obj * 1000:.0f} mm across the fingers -> open to {open_w * 1000:.0f} mm")
        robot.gripper_move(open_w, grip_mps)
    grasp_pad = (to_root @ np.array([center[0], center[1], pad_z, 1.0]))[:3]
    def settle_at(F, g, max_steps=15):
        """Hold at F until the joints are still (two reads 1/3 s apart within 0.0015 rad), at most max_steps."""
        q_prev, n = np.array(robot.proprio()["arm_q"]), 0
        while n < max_steps:
            robot.act_arm([[*F[:3, 3].tolist(), *_quat_wxyz(F[:3, :3]), g]] * 3)
            n += 3
            q = np.array(robot.proprio()["arm_q"])
            if np.abs(q - q_prev).max() < 0.0015:
                break
            q_prev = q

    def poses(Rh):
        Fg = np.eye(4)
        Fg[:3, :3] = Rh
        Fg[:3, 3] = grasp_pad - Rh[:, 2] * PAD
        Fa, Fl = Fg.copy(), Fg.copy()
        Fa[2, 3] += 0.10
        Fl[2, 3] += 0.05
        return Fg, Fa, Fl

    def hold_at(F, g, n):
        robot.act_arm([[*F[:3, 3].tolist(), *_quat_wxyz(F[:3, :3]), g]] * n)

    def wait_fingers(F, g, w_from):
        """The real gripper commands return at once (skill_api): hold at F until the width leaves w_from (the ChefBot
        gripper driver reports it once a command ends; at most 4 s), then 0.3 s more."""
        for _ in range(12):
            hold_at(F, g, 5)
            if abs(float(robot.proprio()["gripper_width_m"]) - w_from) > 0.002:
                break
        hold_at(F, g, 5)
        return float(robot.proprio()["gripper_width_m"])

    F_grasp, F_above, F_lift = poses(R)
    def snap(tag):
        """Both cameras' pictures now (images/<n>_<tag>_<camera>.png in the run's folder)."""
        try:
            for name, cam in robot.observe(("wrist", "pole"))["cameras"].items():
                robot.save_image(f"{tag}_{name}", cam["rgb"])
        except Exception as e:  # noqa: BLE001  (a camera missing must not end the pick)
            robot.log(f"pictures {tag}: {type(e).__name__}: {e}")

    def weigh(F, g, what):
        """Hold at F until the joints are still (under ~0.005 rad/s for 0.66 s; at most 6 s), then weigh_s more: the
        robot-side recording reads the force there. (A fixed short hold at speed was spent catching up, 2026-11-19.)"""
        q_prev, calm, waited = np.array(robot.proprio()["arm_q"]), 0, 0.0
        while calm < 2 and waited < 6.0:
            _move(robot, F, F, g, hold=5)
            q = np.array(robot.proprio()["arm_q"])
            calm = calm + 1 if np.abs(q - q_prev).max() < 0.0015 else 0
            q_prev, waited = q, waited + 5 / HZ
        robot.log(f"weigh {what}: still after {waited:.1f} s; holding {weigh_s:.1f} s")
        _move(robot, F, F, g, hold=int(weigh_s * HZ))
        robot.log(f"weigh {what}: done")

    _move(robot, F0, F_above, 0.0, speed=travel_mps)
    if weigh_s > 0:
        weigh(F_above, 0.0, "empty")
    tries = []
    for attempt in range(2):  # the second: re-opened, back above it, the hand turned 90 deg (no new picture)
        if fast:  # fast to 2.5 cm over the grasp, then the slow last bit, then settle by stillness
            F_mid = F_grasp.copy()
            F_mid[2, 3] += 0.025
            _move(robot, F_above, F_mid, 0.0, speed=travel_mps)
            _move(robot, F_mid, F_grasp, 0.0, speed=descend_mps)
            settle_at(F_grasp, 0.0)
        else:
            _move(robot, F_above, F_grasp, 0.0, hold=15, speed=descend_mps)  # 1 s: the arm settles on the grasp pose
        w_open = float(robot.proprio()["gripper_width_m"])
        if attempt == 0:
            snap("pregrasp")
        robot.gripper_grasp(force_n, grip_mps)
        w = wait_fingers(F_grasp, 1.0, w_open)
        tries.append({"turn_deg": round(math.degrees(turn), 1), "width_mm": round(w * 1000, 1)})
        robot.log(f"attempt {attempt + 1}: hand turned {math.degrees(turn):.0f} deg, fingers stopped at {w * 1000:.1f} mm")
        if w > 0.004 or attempt == 1:
            break
        # closed on nothing: open, back up above it, turn the hand a quarter turn, try again
        robot.gripper_move(open_w, grip_mps)
        wait_fingers(F_grasp, 0.0, w)
        _move(robot, F_grasp, F_above, 0.0)
        turn = (turn + math.pi) % math.pi - math.pi / 2  # +90 deg, kept within +-90
        c, s_ = math.cos(turn), math.sin(turn)
        R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN
        F_grasp2, F_above2, F_lift = poses(R)
        _move(robot, F_above, F_above2, 0.0)
        F_grasp, F_above = F_grasp2, F_above2
    if weigh_s > 0:  # straight back up to the same spot: the same pose as the empty reading
        _move(robot, F_grasp, F_above, 1.0, speed=descend_mps)
        weigh(F_above, 1.0, "holding")
        F_up = F_above
    else:
        _move(robot, F_grasp, F_lift, 1.0, hold=0 if fast else 15, speed=0.06 if fast else descend_mps)
        F_up = F_lift
    robot.log("lifted (pick done)")
    snap("lifted")
    w_lifted = float(robot.proprio()["gripper_width_m"])
    if put_back:  # down to where it was taken, open, back up (empty, arriving from below as the holding reading did)
        _move(robot, F_up, F_grasp, 1.0, speed=0.06 if fast else descend_mps)
        w_now = float(robot.proprio()["gripper_width_m"])
        robot.gripper_move(open_w, grip_mps)
        wait_fingers(F_grasp, 0.0, w_now)
        _move(robot, F_grasp, F_above, 0.0, speed=0.06 if fast else descend_mps)
        if weigh_s > 0:
            weigh(F_above, 0.0, "empty again")
        robot.log("put back")
    w = w_lifted
    held = 0.004 < w < 0.075
    robot.log(f"after the lift: fingers {w * 1000:.1f} mm apart: {'held' if held else 'not held'}")
    return {"ok": held, "reason": "held" if held else ("closed on nothing" if w <= 0.004 else "didn't close"), "width_m": round(w, 4),
            "point_px": [round(u), round(v)], "grasp_pad_odom": [round(float(center[0]), 3), round(float(center[1]), 3), round(pad_z, 3)],
            "object_height_m": round(height, 3), "tries": tries}
