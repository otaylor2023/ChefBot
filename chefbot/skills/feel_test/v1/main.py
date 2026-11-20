"""Feel test, laptop side: one look, then the open hand lowered around the object (see run)."""
import json
import math

import numpy as np

MODEL = "gemini-robotics-er-2-preview"
HZ = 15.0
TIPS = 0.148  # m: fingertips from the flange (tcp.py touch)
R_DOWN = np.array([[0.70739, -0.70683, 0.0], [-0.70683, -0.70739, 0.0], [0.0, 0.0, -1.0]])  # fingers close along root y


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




def _row(p, R, g=0.0):
    return [float(p[0]), float(p[1]), float(p[2]), *_quat_wxyz(R), g]


def _line(robot, a, b, R, speed, g=0.0):
    n = max(10, int(math.ceil(np.linalg.norm(np.asarray(b) - np.asarray(a)) / speed * HZ)))
    return robot.act_arm([_row(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * k / n, R, g) for k in range(1, n + 1)])


def _still(robot, p, R, max_s=6.0):
    q0, calm, t = np.array(robot.proprio()["arm_q"]), 0, 0.0
    while calm < 2 and t < max_s:
        robot.act_arm([_row(p, R)] * 5)
        q = np.array(robot.proprio()["arm_q"])
        calm = calm + 1 if np.abs(q - q0).max() < 0.0015 else 0
        q0, t = q, t + 5 / HZ
    return t


def run(robot, object="spoon's handle (the shaft), midway along it", counter_z=0.471, hover=0.05, speed_mps=0.06,
        offset_x=0.0, offset_y=0.0, turn_deg=0.0):
    """One look: Gemini's point, depth's center and long axis (as pick_up/gemini_ready_v1 finds them). Then the open
    hand, pointing down, fingers across the long axis turned a further turn_deg, goes to that center plus
    (offset_x, offset_y) (root frame), its fingertips `hover` over the counter (counter_z, from today's touches).
    For the eyes-closed test: where vision put it is returned, for grading only."""
    robot.gripper_move(0.08, 0.05)
    cam = robot.observe(("wrist",))["cameras"]["wrist"]
    rgb = cam["rgb"]
    robot.save_image("wrist", rgb)
    pt = None
    for _ in range(2):
        try:
            pt = _point(robot, rgb, object)
            break
        except ValueError:
            continue
    if pt is None:
        return {"ok": False, "reason": f"gemini doesn't see a {object}"}
    u, v = pt
    robot.save_image("point", _marked(rgb, u, v))
    around = _cloud(cam, u, v, 120)
    P = np.median(_cloud(cam, u, v, 4), 0)
    flat = np.linalg.norm(around[:, :2] - P[:2], axis=1)
    ring = around[(flat > 0.07) & (flat < 0.15) & (around[:, 2] < P[2] + 0.005), 2]
    counts, edges = np.histogram(ring, bins=np.arange(ring.min(), ring.max() + 0.011, 0.01))
    k = int(np.argmax(counts))
    surface = float(np.median(ring[(ring >= edges[k]) & (ring <= edges[k + 1])]))
    body = around[(flat < 0.06) & (around[:, 2] > surface + 0.005)]
    if len(body) < 10:
        return {"ok": False, "reason": "nothing stands above the surface there"}
    center = np.median(body[:, :2], 0)
    near = body[np.linalg.norm(body[:, :2] - center, axis=1) < 0.05][:, :2]
    evals, evecs = np.linalg.eigh(np.cov((near - near.mean(0)).T))
    long_axis = evecs[:, 1]
    want = np.array([-long_axis[1], long_axis[0]])  # the fingers close across it; at R_DOWN they close along root y
    turn = math.atan2(want[1], want[0]) - math.pi / 2
    turn = (turn + math.pi / 2) % math.pi - math.pi / 2
    p = robot.proprio()
    c_root = (_root_from_odom(p) @ np.array([center[0], center[1], 0.0, 1.0]))[:2]
    total = turn + math.radians(turn_deg)
    c, s_ = math.cos(total), math.sin(total)
    R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN
    goal = np.array([c_root[0] + offset_x, c_root[1] + offset_y, counter_z + hover + TIPS])
    robot.log(f"vision: shaft center {np.round(c_root, 4).tolist()} (root), long axis {np.round(long_axis, 2).tolist()}; "
              f"hand to {np.round(goal, 4).tolist()} (offset {offset_x * 1000:.0f}, {offset_y * 1000:.0f} mm), turned "
              f"{math.degrees(total):.0f} deg ({turn_deg:.0f} past across)")
    F0 = np.array(robot.proprio()["flange_pose_root"])
    _line(robot, F0[:3, 3], goal, R, speed_mps)
    t = _still(robot, goal, R)
    fin = np.array(robot.proprio()["flange_pose_root"])[:3, 3]
    return {"ok": True, "reason": "placed", "vision_center_root": np.round(c_root, 4).tolist(),
            "long_axis": np.round(long_axis, 3).tolist(), "across_turn_deg": round(math.degrees(turn), 1),
            "offset_m": [offset_x, offset_y], "turn_deg": turn_deg, "flange_root": np.round(fin, 4).tolist(),
            "still_s": round(t, 1)}
