"""Jack's kitchen object map (perception/kitchen_map.py, the real robot's) in RoboCasa: the same KitchenMap and
MemoryMap (3D clusters on the counter tops, label votes, "gone" when the depth reaches the bare top), fed from the
simulator's cameras instead of the robot's, and with the fridge's shelves as tops too (the real map leaves the fridge
out). What the cameras see is placed by depth and the camera's pose, as on the robot; the detections are the
simulator's segmentation (exact masks, true labels: an upper bound on the detector, not on the mapping).

    om = SimObjectMap(env)
    om.look()                       # the shoulder camera's frame into the map
    om.objects()                    # KitchenMap.objects(): [{name, label, xyz, counter, fixture, status, ...}]
    om.world_map(start)             # the agent's WorldMap: the fixtures of `start` and the objects seen, nothing else
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from chefbot.agent.world.map import MapEntry, WorldMap
from chefbot.interface.types import MotionStatus
from chefbot.environments.robocasa.detector import named_fixtures, scene_objects
from chefbot.environments.robocasa.spawn import _compartment, _ray_down
from chefbot.perception.kitchen_map import KitchenMap
from chefbot.perception.memory_map import MemoryMap
from chefbot.perception.pole_geometry import Counter

_TOPS = {"counter", "stove", "island", "table"}  # fixtures whose top things stand on
_SHELF_MIN_GAP = 0.12  # m between two surfaces for the lower one to count as a shelf (room for an object on it)


def tops(env) -> list[Counter]:
    """Every top an object can stand on, as perception's Counter boxes: the counters' (and the stove's) tops, and the
    shelves inside the fridge (each a box at its height, the fridge's side only, its fixture "fridge")."""
    out = []
    for f in named_fixtures(env):
        box = f.box
        size = np.array([np.linalg.norm(box.width), np.linalg.norm(box.depth)])
        yaw = math.atan2(box.width[1], box.width[0])
        if f.label in _TOPS:
            out.append(Counter(f.name, f.name, np.asarray(box.center[:2], float), size, yaw, float(box.top)))
        elif f.label == "fridge":
            u0, u1 = _compartment(env, f)
            centre = box.point((u0 + u1) / 2, 0.5, 0.0)[:2]
            z, k = box.top - 0.02, 0
            last = math.inf
            while z > 0.3:
                geom, surface = _ray_down(env, float(centre[0]), float(centre[1]), z)
                if geom < 0:
                    break
                if last - surface >= _SHELF_MIN_GAP:
                    k += 1
                    shelf = np.array([size[0] * (u1 - u0), size[1]])
                    out.append(Counter(f"{f.name}_shelf_{k}", f.name, np.asarray(centre, float), shelf, yaw, float(surface)))
                last, z = surface, surface - 0.02
    return out


def _spec_file(counters: list[Counter]) -> Path:
    """A spec.yaml for KitchenMap (its counters are replaced after; the file only names the frame's boxes)."""
    obstacles = [{"name": c.name, "fixture": c.fixture, "height_m": c.height,
                  "box": {"center": [float(c.center[0]), float(c.center[1])], "size": [float(c.size[0]), float(c.size[1])],
                          "yaw_deg": math.degrees(c.yaw)}} for c in counters]  # fmt: skip
    path = Path(tempfile.mkdtemp(prefix="sim_spec_")) / "spec.yaml"
    path.write_text(yaml.safe_dump({"obstacles": obstacles}))
    return path


class SimObjectMap:
    def __init__(self, env, cameras: tuple[str, ...] | None = None, min_views: int = 2, log=lambda *a: None):
        self.env = env
        self.cameras = cameras or (env.config.shoulder_camera,)
        self.counters = tops(env)
        self.km = KitchenMap(_spec_file(self.counters), min_views=min_views, log=log)
        self.km.counters = self.counters  # with the fridge's shelves (KitchenMap keeps tops under 1.2 m)
        self.km.mm = MemoryMap(self.counters, None)
        self._labels = {body: label for _, label, body in scene_objects(env)}

    def detections(self, cam: str) -> list[dict]:
        """The objects in `cam`'s view from the simulator's segmentation: {label, score, box, poly} (as the vision
        server's), one per object, its mask's outline."""
        env = self.env
        seg = env.get_camera_segmentation(cam)  # geom id per pixel, -1 none
        model = env.model
        roots = np.where(seg >= 0, model.body_rootid[model.geom_bodyid[np.clip(seg, 0, None)]], -1)
        dets = []
        for body, label in self._labels.items():
            mask = (roots == body).astype(np.uint8)
            if mask.sum() < 30:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = max(contours, key=cv2.contourArea).reshape(-1, 2)
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            dets.append({"label": label, "score": 1.0, "box": [int(x0), int(y0), int(x1), int(y1)], "poly": poly.tolist()})
        return dets

    def look(self, t: float | None = None) -> dict:
        """Each camera's frame into the map. Returns {camera: KitchenMap.add_frame's summary, with its detections}."""
        out = {}
        for cam in self.cameras:
            frame = self.env.get_camera_rgbd(cam)
            dets = self.detections(cam)
            info = self.km.add_frame(frame.rgb, frame.depth, frame.intrinsics, frame.cam_to_world, dets,
                                     t=time.time() if t is None else t, camera=cam)  # fmt: skip
            out[cam] = {**info, "seen": sorted({d["label"] for d in dets})}
        return out

    def objects(self) -> list[dict]:
        return self.km.objects()

    def world_map(self, start: WorldMap) -> WorldMap:
        """The agent's map: the fixtures of `start` (no objects from it) and every object the cameras placed, by its
        name, where it was seen, in the fixture whose top it stands on."""
        entries = [e for e in start.list() if e.kind != "object"]
        for o in self.objects():
            if o.get("status") != "seen" or o.get("xyz") is None:
                continue
            name = o["name"].replace(" ", "_")
            entries.append(MapEntry(name, (float(o["xyz"][0]), float(o["xyz"][1])), kind="object", inside=o.get("fixture")))
        return WorldMap(entries, start.frame)


# -- The sweep ----------------------------------------------------------------------------------------------------------

STOP_EVERY_M = 1.2  # along a counter's front: one stop per this much of its length
STANDOFF_M = 0.9  # how far in front of a top the base stands to look at it
LOOKS = 2  # frames per stop (an object needs MIN_VIEWS sightings)


def stops(env) -> list[tuple[str, "Pose2D"]]:
    """Where the base stands to look at each top: along every counter's (and the stove's) front, one stop per
    STOP_EVERY_M of its length, STANDOFF_M out, facing it. The fridge is looked into separately (it is opened)."""
    from chefbot.interface.types import Pose2D

    out = []
    for f in named_fixtures(env):
        if f.label not in _TOPS:
            continue
        box, face = f.box, f.box.facing
        n = max(1, math.ceil(float(np.linalg.norm(box.width)) / STOP_EVERY_M))
        for i in range(n):
            front = box.point((i + 0.5) / n, 0.0, 0.0)[:2] + STANDOFF_M * face
            out.append((f"{f.name}" + (f" ({i + 1}/{n})" if n > 1 else ""), Pose2D(float(front[0]), float(front[1]), math.atan2(-face[1], -face[0]))))
    return out


def explore(om: SimObjectMap, robot, call, log=print) -> list[dict]:
    """The sweep: every counter's and the stove's stops (robot.go_to_pose, then LOOKS frames), then the fridge
    (go_to, detect its handle, align, open, LOOKS frames, close: `call(tool, **args)` runs the agent's tools). Returns
    one record per stop: {stop, reached, seen}."""
    record = []
    for name, pose in stops(om.env):
        robot.go_to_pose(pose)
        result = robot.wait()
        reached = result.status == MotionStatus.SUCCESS
        seen = sorted({lab for _ in range(LOOKS) for cam in om.look().values() for lab in cam["seen"]}) if reached else []
        log(f"stop {name}: {'reached' if reached else result.message}; sees {', '.join(seen) or 'nothing'}")
        record.append({"stop": name, "reached": reached, "seen": seen})
    for fridge in (f.name for f in named_fixtures(om.env) if f.label == "fridge"):
        ok = call("go_to", place=fridge).success
        handle = None
        if ok:
            found = call("detect", classes=["fridge handle"]).data.get("detections", [])
            handle = next((d["id"] for d in found if d["label"] == "fridge handle"), None)
        opened = handle is not None and call("align", id=handle).success and call("open", id=handle).success
        seen = sorted({lab for _ in range(LOOKS) for cam in om.look().values() for lab in cam["seen"]}) if opened else []
        if opened:
            call("close", id=fridge)
        log(f"stop {fridge} (opened): {'looked inside' if opened else 'could not open it'}; sees {', '.join(seen) or 'nothing'}")
        record.append({"stop": f"{fridge} (opened)", "reached": opened, "seen": seen})
    return record
