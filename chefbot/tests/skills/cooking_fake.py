"""A fake robot for the cooking skills (tests only): the chefbot-v1 calls they make, on a kitchen counter of simple
shapes, so each skill runs end to end before it meets the robot.

What it models: the arm takes a clipped step toward each act_arm target (the medium profile's 0.1 m/s, 0.5 rad/s;
no IK, no joint limits, everything reachable); the base holds at the odom origin. Cameras: the wrist (the real
mount on the flange) and the pole (fixed on the base), ray-cast depth of the shapes, each shape drawn in its own colour
so detect() finds it by its name and segment() by its colour. The hand: a grasp closes on whatever lies between the
pads (and then carries it rigidly), a move opens it. Contact: the fingertips, and the bottom of what the hand holds,
can't go into the counter, the pan's floor or a button's top; pressing on them gives an upward force estimate.

Not modelled: physics of what is poured or stirred, dynamics, the gripper's timing, real perception noise.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

H, W = 480, 640
K_WRIST = np.array([[392.41, 0.0, 321.596], [0.0, 392.0, 245.738], [0.0, 0.0, 1.0]])
K_POLE = np.array([[382.162, 0.0, 318.684], [0.0, 381.779, 248.539], [0.0, 0.0, 1.0]])
T_FLANGE_WRIST = np.array([[0.7034, -0.71077, 0.0056, 0.02794], [0.71071, 0.70317, -0.02112, -0.04084],
                           [0.01108, 0.01884, 0.99976, 0.01504], [0, 0, 0, 1.0]])
PADS, TIPS = 0.1301, 0.1395
CLOSE_ANGLE = np.pi / 4
LIN, ANG = 0.1 / 15, 0.5 / 15  # per control step
TABLE_Z = 0.46  # the counter's top in the root frame (0.90 m counter, the arm's plate 0.44 m up)


def look_at(eye, target, up=(0, 0, 1.0)):
    """A camera pose (OpenCV axes: z forward, y down) at eye looking at target."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


T_POLE = look_at(np.array([-0.25, 0.28, 0.60]), np.array([0.55, -0.05, TABLE_Z]))


class Shape:
    """A box (local half sizes) or a vertical cylinder (radius, z from 0 to height), posed by T (4x4)."""

    def __init__(self, name, kind, T, color, size=None, radius=None, height=None, names=(), solid_top=True):
        self.name, self.kind, self.T, self.color = name, kind, np.asarray(T, float), np.asarray(color, np.uint8)
        self.size, self.radius, self.height = size, radius, height
        self.names = (name,) + tuple(names)
        self.solid_top = solid_top
        self.parent = None  # another Shape this one moves with
        self.held = False

    def pose(self):
        return self.T if self.parent is None else self.parent.pose() @ self.T

    @property
    def hidden(self):
        """Held (it moves with the hand, not drawn), or part of something held."""
        return self.held or (self.parent is not None and self.parent.hidden)

    def hit(self, o, d):
        """Distance along each ray (inf for a miss). o: (3,), d: (N, 3), world."""
        P = np.linalg.inv(self.pose())
        oo = P[:3, :3] @ o + P[:3, 3]
        dd = d @ P[:3, :3].T
        if self.kind == "box":
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-np.asarray(self.size) - oo) / dd
                t2 = (np.asarray(self.size) - oo) / dd
            tn = np.nanmax(np.minimum(t1, t2), axis=1)
            tf = np.nanmin(np.maximum(t1, t2), axis=1)
            ok = (tf >= tn) & (tf > 0)
            return np.where(ok, np.where(tn > 0, tn, np.inf), np.inf)
        # a vertical cylinder: its side (outer wall) and its top disc (or, open, its floor at 1/8 of its height)
        a = dd[:, 0] ** 2 + dd[:, 1] ** 2
        b = 2 * (oo[0] * dd[:, 0] + oo[1] * dd[:, 1])
        c = oo[0] ** 2 + oo[1] ** 2 - self.radius ** 2
        disc = b * b - 4 * a * c
        t = np.full(len(dd), np.inf)
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.sqrt(np.maximum(disc, 0))
            for tt in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
                z = oo[2] + tt * dd[:, 2]
                ok = (disc >= 0) & (tt > 0) & (z >= 0) & (z <= self.height)
                t = np.where(ok & (tt < t), tt, t)
            cap = self.height if self.solid_top else self.height / 8
            tc = (cap - oo[2]) / dd[:, 2]
            p = oo[:2] + tc[:, None] * dd[:, :2]
            inside = (tc > 0) & ((p ** 2).sum(1) <= self.radius ** 2)
            t = np.where(inside & (tc < t), tc, t)
        return t

    def top_at(self, xy):
        """The height of this shape's top surface over xy (world), or None if xy is not over it (boxes and cylinders
        posed upright only)."""
        T = self.pose()
        local = np.linalg.inv(T) @ np.r_[xy[0], xy[1], 0.0, 1.0]
        if self.kind == "box":
            if abs(local[0]) <= self.size[0] and abs(local[1]) <= self.size[1]:
                return float(T[2, 3] + self.size[2])
            return None
        if local[0] ** 2 + local[1] ** 2 <= self.radius ** 2:
            return float(T[2, 3] + (self.height if self.solid_top else self.height / 8))
        return None


def box(name, center, size, color, yaw=0.0, **kw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = center
    return Shape(name, "box", T, color, size=np.asarray(size, float) / 2, **kw)


def cylinder(name, base_center, radius, height, color, **kw):
    T = np.eye(4)
    T[:3, 3] = base_center
    return Shape(name, "cyl", T, color, radius=radius, height=height, **kw)


def kitchen():
    """The counter in front of the robot, with every thing the cooking skills reach for."""
    s = [box("counter", [0.60, 0.0, TABLE_Z - 0.01], [0.9, 1.4, 0.02], [180, 180, 180]),
         cylinder("cup", [0.50, 0.22, TABLE_Z], 0.033, 0.09, [200, 40, 40], names=("ingredient cup", "red cup")),
         cylinder("pan", [0.62, -0.12, TABLE_Z], 0.14, 0.06, [60, 60, 60], solid_top=False, names=("saute pan",)),
         cylinder("pot", [0.50, -0.36, TABLE_Z], 0.12, 0.18, [90, 90, 120], solid_top=False, names=("pasta pot",)),
         box("button", [0.80, 0.10, TABLE_Z + 0.001], [0.025, 0.025, 0.002], [20, 220, 20], names=("power button",)),
         box("spoon handle", [0.50, 0.42, TABLE_Z + 0.03], [0.20, 0.016, 0.012], [150, 100, 50], names=("wooden spoon", "spoon")),
         box("spoon bowl", [0.36, 0.42, TABLE_Z + 0.03], [0.07, 0.045, 0.012], [150, 100, 50], names=("wooden spoon", "spoon")),
         box("sieve handle", [0.50, -0.36 - 0.12 - 0.07, TABLE_Z + 0.185], [0.02, 0.16, 0.01], [200, 170, 120], names=("mesh sieve", "sieve", "wooden handle")),
         cylinder("sieve basket", [0.50, -0.36, TABLE_Z + 0.05], 0.10, 0.13, [210, 210, 210], solid_top=False, names=("mesh sieve", "sieve")),
         ]
    by = {x.name: x for x in s}
    for child, parent in (("spoon bowl", "spoon handle"), ("sieve basket", "sieve handle")):  # parts ride on their handle
        c, p = by[child], by[parent]
        c.parent, c.T = p, np.linalg.inv(p.T) @ c.T
    return s


class FakeRobot:
    def __init__(self, shapes=None, start=(0.40, 0.0, 0.80)):
        self.shapes = shapes if shapes is not None else kitchen()
        R = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])  # hand down
        self.F = np.eye(4)
        self.F[:3, :3], self.F[:3, 3] = R, start
        self.width, self.closed, self.step = 0.078, False, 0
        self.held = None  # (shape, its pose in the flange)
        self.logs, self.images, self.path, self.force_on = [], {}, [], np.zeros(3)
        self._colors = {}
        self._seen = []  # the images observe() returned, with their depth and camera (for llm's pointing)
        self.base = np.zeros(3)
        self.arm_only = True  # cooking_run.run sets it from the skill's manifest  # the base in odom (x, y, yaw): act_base moves it, the arm (and what it holds) riding along

    # -- the API ----------------------------------------------------------------------------------------------------
    def proprio(self):
        p = {"step": self.step, "sim_time_s": self.step / 15, "flange_pose_odom": self.F.tolist(),
             "flange_pose_root": (np.linalg.inv(self._B()) @ self.F).tolist(), "base_pose_odom": self.base.tolist(), "gripper_width_m": self.width,
             "gripper_closed_cmd": self.closed, "gripper_status": {"busy": False, "result": self._result},
             "arm_q": [0.0] * 7, "arm_q_cmd": [0.0] * 7, "ee_wrench_odom": [*self.force_on, 0, 0, 0]}
        return p

    _result = "reached"

    def _B(self):
        c, s_ = np.cos(self.base[2]), np.sin(self.base[2])
        B = np.eye(4)
        B[:2, :2] = [[c, -s_], [s_, c]]
        B[:2, 3] = self.base[:2]
        return B

    def act_arm(self, rows):
        steps = []
        for r in np.asarray(rows, float).reshape(-1, 8):
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([r[4], r[5], r[6], r[3]]).as_matrix()
            T[:3, 3] = r[:3]
            T = self._B() @ T  # the root frame (the base) into odom
            self._step_toward(T)
            e = np.linalg.norm(T[:3, 3] - self.F[:3, 3])
            rot = Rotation.from_matrix(self.F[:3, :3].T @ T[:3, :3]).magnitude()
            steps.append({"pos_error_m": float(e), "rot_error_rad": float(rot), "base_error_m": 0.0, "ik_ok": True})
        return {"proprio": self.proprio(), "steps": steps}

    def act_joints(self, rows):
        n = len(np.asarray(rows).reshape(-1, 8))
        self.step += n
        return {"proprio": self.proprio(), "steps": [{"pos_error_m": 0.0, "rot_error_rad": 0.0, "base_error_m": 0.0, "ik_ok": True}] * n}

    def act(self, rows):
        raise RuntimeError("arm-only skill: act refused")

    def act_base(self, rows):
        rows = np.asarray(rows, float).reshape(-1, 3)
        if self.arm_only:
            raise RuntimeError("arm-only skill: act_base refused")
        for r in rows:  # the arm's joints held: the flange and what it holds move with the base
            M = np.linalg.inv(self._B())
            self.base = r.copy()
            self.F = self._B() @ M @ self.F
            self.step += 1
            self.path.append((self.F.copy(), None if self.held is None else self.F @ self.held[1]))
        return {"proprio": self.proprio(), "steps": [{"pos_error_m": 0.0, "rot_error_rad": 0.0, "base_error_m": 0.0, "ik_ok": True}] * len(rows)}

    def gripper_move(self, width_m, speed_mps=0.05):
        if self.held is not None and width_m > self.width + 0.002:
            shape, Tf = self.held
            shape.T, shape.parent, shape.held = self.F @ Tf, None, False
            self._settle(shape)
            self.held = None
        self.width, self.closed, self._result = float(width_m), False, "reached"
        return {"proprio": self.proprio()}

    def gripper_grasp(self, force_n=20.0, speed_mps=0.05):
        self.closed = True
        shape, w = self._between_pads()
        if shape is None:
            self.width, self._result = 0.0003, "empty"
        else:
            self.width, self._result = w, "held"
            root = shape
            while root.parent is not None:
                root = root.parent
            self.held = (root, np.linalg.inv(self.F) @ root.pose())
            root.held = True
        return {"proprio": self.proprio()}

    def observe(self, cameras=None):
        cams = {}
        if self.held:
            held_shape, flange_to_shape = self.held
            held_shape.T = self.F @ flange_to_shape
        for name in cameras or ("wrist", "pole"):
            T = self.F @ T_FLANGE_WRIST if name == "wrist" else self._B() @ T_POLE
            Kc = K_WRIST if name == "wrist" else K_POLE
            rgb, depth = self._render(T, Kc)
            cams[name] = {"rgb": rgb, "depth": depth, "K": Kc, "model": "pinhole", "D": None, "cam_to_odom": T}
            self._seen.append((rgb, depth, Kc, T))
        return {"proprio": self.proprio(), "cameras": cams}

    # Gemini's pointing (cookkit.gemini_points), from the scene: each key it is asked for is a point on a shape
    def _gemini_targets(self):
        by = {x.name: x for x in self.shapes}
        out = {}
        if "sieve handle" in by and not by["sieve handle"].hidden:
            H = by["sieve handle"].pose()
            sz = by["sieve handle"].size
            ax = int(np.argmax(sz[:2]))
            B = by["sieve basket"].pose()
            ends = [(H @ np.r_[[sx * sz[0], 0, 0] if ax == 0 else [0, sx * sz[1], 0], 1.0])[:3] for sx in (-1, 1)]
            ends.sort(key=lambda e: np.linalg.norm(e[:2] - B[:2, 3]))
            out["handle_base"], out["handle_end"] = ends
            out_dir = (ends[1] - ends[0])[:2] / np.linalg.norm((ends[1] - ends[0])[:2])
            r_ = by["sieve basket"].radius
            top = (B @ np.r_[0, 0, by["sieve basket"].height, 1.0])[:3]
            out["rim_far"] = top - np.r_[r_ * out_dir, 0.0]
        if "pan" in by:
            P = by["pan"].pose()
            out["pan"] = (P @ np.r_[0, 0, by["pan"].height / 8, 1.0])[:3]
            out["pan_rim"] = (P @ np.r_[-by["pan"].radius, 0, by["pan"].height, 1.0])[:3]
        return out

    def llm(self, model, prompt, images=None, max_output_tokens=1024, thinking_budget=0, response_schema=None,
            temperature=None):
        import json
        import re

        img = images[0]
        rgb, depth, Kc, T = next(v for v in reversed(self._seen) if v[0] is img or np.array_equal(v[0], img))
        keys = re.findall(r"^- ([a-z_]+):", prompt, flags=re.M)
        targets = self._gemini_targets()
        H, W = depth.shape
        ans = {}
        for k in keys:
            ans[k] = {"found": False}
            if k not in targets:
                continue
            q = np.linalg.inv(T) @ np.r_[targets[k], 1.0]
            if q[2] <= 0.05:
                continue
            u, v = Kc[0, 0] * q[0] / q[2] + Kc[0, 2], Kc[1, 1] * q[1] / q[2] + Kc[1, 2]
            if not (0 <= u < W and 0 <= v < H):
                continue
            d = depth[int(v), int(u)]
            if d <= 0 or abs(d - q[2]) > 0.03:  # something in front of it
                continue
            ans[k] = {"found": True, "point": [int(round(v / H * 1000)), int(round(u / W * 1000))]}
        return {"text": json.dumps(ans), "cost_usd": 0.0, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0}

    def detect(self, image, queries, model="grounding-dino", threshold=0.1):
        out = []
        for q in queries:
            for s in self.shapes:
                if s.hidden or not any(q.lower() in n or n in q.lower() for n in s.names):
                    continue
                m = np.all(image == s.color, axis=-1)
                if m.sum() < 15:
                    continue
                v, u = np.nonzero(m)
                box_ = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
                if any(np.allclose(box_, d["box"]) for d in out):
                    continue
                out.append({"label": q, "score": 0.6, "box": box_})
        # one thing made of parts (the spoon): one box around all of its colour
        merged = {}
        for d in out:
            merged.setdefault(d["label"], []).append(d["box"])
        res = []
        for q, boxes in merged.items():
            b = [min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes)]
            self._colors[tuple(b)] = [s.color for s in self.shapes if not s.hidden and any(q.lower() in n or n in q.lower() for n in s.names)]
            res.append({"label": q, "score": 0.6, "box": b})
        return res

    def segment(self, image, boxes=None, points=None, point_labels=None, model="sam2"):
        masks = []
        for b in boxes or []:
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            m = np.zeros(image.shape[:2], bool)
            for color in self._colors.get(tuple(float(v) for v in b), []):
                m[y0:y1 + 1, x0:x1 + 1] |= np.all(image[y0:y1 + 1, x0:x1 + 1] == color, axis=-1)
            masks.append(m)
        return np.array(masks)

    def log(self, *msg):
        self.logs.append(" ".join(str(m) for m in msg))

    def save_image(self, name, image):
        self.images[name] = np.asarray(image)

    show = save_image

    def budget(self):
        return {"control_steps": 10 ** 6, "think_s": 1e9, "model_usd": 1e9}

    # -- the world --------------------------------------------------------------------------------------------------
    def _render(self, T, Kc):
        v, u = np.indices((H, W))
        d = np.stack([(u - Kc[0, 2]) / Kc[0, 0], (v - Kc[1, 2]) / Kc[1, 1], np.ones((H, W))], -1).reshape(-1, 3)
        z_cam = d[:, 2].copy()
        dw = d @ T[:3, :3].T
        dw /= np.linalg.norm(dw, axis=1, keepdims=True)
        best = np.full(len(dw), np.inf)
        rgb = np.zeros((H * W, 3), np.uint8)
        for s in self.shapes:
            t = s.hit(T[:3, 3], dw)
            near = t < best
            best = np.where(near, t, best)
            rgb[near] = s.color
        depth = np.where(np.isfinite(best), best / np.linalg.norm(d, axis=1) * z_cam, 0.0)
        return rgb.reshape(H, W, 3), depth.reshape(H, W).astype(np.float32)

    def _support(self, xy, exclude=None):
        tops = [s.top_at(xy) for s in self.shapes if not s.hidden and s is not exclude and (s.parent is None)]
        tops = [t for t in tops if t is not None]
        return max(tops) if tops else -np.inf

    def _contact_points(self, F):
        """The points that can't go into a surface: the fingertips, and the lowest point of what the hand holds."""
        close = F[:3, :3] @ np.array([np.cos(CLOSE_ANGLE), np.sin(CLOSE_ANGLE), 0.0])
        tip = F[:3, 3] + TIPS * F[:3, 2]
        pts = [tip + 0.5 * (self.width + 0.01) * close, tip - 0.5 * (self.width + 0.01) * close]  # each finger's tip
        if self.held is not None:
            shape, Tf = self.held
            P = F @ Tf
            if shape.kind == "cyl":
                pts.append(P[:3, 3])  # the cup's bottom centre
            for part in [shape] + [s for s in self.shapes if s.parent is shape]:
                Q = P if part is shape else P @ part.T
                if part.kind == "box":
                    for sx in (-1, 1):  # the far end of a long box (the spoon's bowl end)
                        pts.append((Q @ np.r_[sx * part.size[0], 0, -part.size[2], 1.0])[:3])
        return pts

    def _step_toward(self, T):
        dp = T[:3, 3] - self.F[:3, 3]
        n = np.linalg.norm(dp)
        newp = self.F[:3, 3] + (dp if n <= LIN else dp * LIN / n)
        rel = Rotation.from_matrix(self.F[:3, :3].T @ T[:3, :3]).as_rotvec()
        a = np.linalg.norm(rel)
        newR = self.F[:3, :3] @ Rotation.from_rotvec(rel if a <= ANG else rel * ANG / a).as_matrix()
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = newR, newp
        # contact: lift the whole move back up so no contact point is under the surface below it
        pen = 0.0
        held = self.held[0] if self.held else None
        for p in self._contact_points(G):
            pen = max(pen, self._support(p[:2], exclude=held) - p[2])
        if pen > 0:
            G[2, 3] += pen  # held up by the surface; it pushes back the harder the arm is sent into it
        self.force_on = np.array([0.0, 0.0, min(60.0, 1500.0 * max(0.0, G[2, 3] - T[2, 3]))]) if pen > 0 else np.zeros(3)
        self.F = G
        self.step += 1
        self.path.append((self.F.copy(), None if self.held is None else (self.F @ self.held[1]).copy()))

    def _between_pads(self):
        """What lies across the pads (a sample of points along the closing line, 1.5 cm either side of the pads' middle
        along the approach) and its width there."""
        c = self.F[:3, 3] + PADS * self.F[:3, 2]
        close = self.F[:3, :3] @ np.array([np.cos(CLOSE_ANGLE), np.sin(CLOSE_ANGLE), 0.0])
        for s in self.shapes:
            if s.hidden:
                continue
            P = np.linalg.inv(s.pose())
            hits = []
            for t in np.linspace(-0.04, 0.04, 81):
                # A narrow bar can also seat behind the closing pads, against the inner fingers.
                depths = (-0.032, -0.024, -0.016, -0.008, 0.0, 0.008) if s.kind == "box" else (-0.008, 0.0, 0.008)
                for a in depths:
                    q = P @ np.r_[c + t * close + a * self.F[:3, 2], 1.0]
                    inside = (np.all(np.abs(q[:3]) <= s.size) if s.kind == "box" else
                              (q[0] ** 2 + q[1] ** 2 <= s.radius ** 2 and 0 <= q[2] <= s.height))
                    if inside:
                        hits.append(t)
            if hits:
                return s, float(max(hits) - min(hits))
        return None, 0.0

    def _settle(self, shape):
        """Let go: what was held drops straight down onto what is under it (kept upright)."""
        T = shape.T
        R = T[:3, :3]
        if shape.kind == "cyl" and R[2, 2] > 0.9:
            T[:3, :3] = Rotation.from_euler("z", Rotation.from_matrix(R).as_euler("zyx")[0]).as_matrix()
            T[2, 3] = self._support(T[:2, 3], exclude=shape)
