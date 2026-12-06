"""Pictures of the benchmark's scene variation: one recipe spawned in several kitchens and variants, each rendered from
a camera placed over the work area (a contact sheet PNG, a still per scene, and a short MP4 that circles each one).
Free: no LLM, only the simulator.

    python -m chefbot.bench.showcase --out showcase/bench --job fried_sausage
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from chefbot.bench.variants import Scene, make_variant, split_of

CAM = "robot0_agentview_center"  # a robot camera, moved to look over the scene (its pose is set in its body's frame)
W, H = 640, 480

SCENES = [
    ("before: layout 2 (the only kitchen any past run used)", {"layout": 2}),
    ("after: layout 5, RoboCasa test split", {"layout": 5}),
    ("after: layout 25, RoboCasa train split", {"layout": 25}),
    ("after: layout 5 + 3 distractors", {"layout": 5, "distractors": 3}),
    ("after: layout 5, sausage hidden in the fridge", {"layout": 5, "hidden": "fridge"}),
]


def _look_at(env, cam_id: int, eye, target, fovy: float = 60.0) -> None:
    """Put camera `cam_id` at `eye` (world) looking at `target`, through its body's current pose."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r_world = np.stack([x, y, z], axis=1)
    body = int(env.model.cam_bodyid[cam_id])
    rb, pb = env.data.xmat[body].reshape(3, 3), env.data.xpos[body]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (rb.T @ r_world).flatten())
    env.model.cam_mode[cam_id] = 0
    env.model.cam_pos[cam_id] = rb.T @ (eye - pb)
    env.model.cam_quat[cam_id] = quat
    env.model.cam_fovy[cam_id] = fovy
    mujoco.mj_forward(env.model, env.data)


def _view(env, report: list[dict], hidden: bool):
    """(target, outward direction, distance, height) for the scene's picture: the counter objects seen from the room,
    or the open fridge's shelf."""
    from chefbot.environments.robocasa.detector import named_fixtures

    fixtures = {f.name: f for f in named_fixtures(env)}
    if hidden:
        inside = next(r for r in report if r["inside"])
        fixture = fixtures.get(inside["fixture"])
        return np.array(inside["xyz"]), fixture.box.facing, 1.7, 0.55
    on = [r for r in report if not r["inside"]]
    target = np.mean([r["xyz"] for r in on], axis=0)
    fixture = fixtures[on[0]["fixture"]]
    return target, fixture.box.facing, 2.0, 1.3


def render_scene(job: str, scene: Scene, seed: int = 0, orbit_frames: int = 0) -> dict:
    """Build `job` in `scene` and render it: {variant, layout, style, objects, image, frames}."""
    from chefbot.environments.robocasa.config import RoboCasaConfig
    from chefbot.environments.robocasa.env import RoboCasaEnv

    variant, task, changed = make_variant(job, scene, seed)
    rc = task["robocasa"]
    config = RoboCasaConfig.load(layout=rc["layout"], style=rc["style"], seed=seed)
    config = dataclasses.replace(config, objects=tuple(dict(o) for o in rc["objects"]))
    env = RoboCasaEnv(config, render=True)
    try:
        report = env.spawn_report
        hidden = any(r["inside"] for r in report)
        if hidden:  # open the fridge for the picture (the run starts with it closed)
            fridge = next(f for f in env.suite.fixtures.values() if type(f).__name__.endswith("Fridge") or "fridge" in type(f).__name__.lower())
            with env.lock:
                fridge.open_door(env.suite)
                mujoco.mj_forward(env.model, env.data)
        target, out, dist, rise = _view(env, report, hidden)
        cam_id = env.model.camera(CAM).id
        env.get_camera_rgbd(CAM)  # makes the offscreen context on the render thread

        def shot(angle: float) -> np.ndarray:
            c, s = math.cos(angle), math.sin(angle)
            d = np.array([out[0] * c - out[1] * s, out[0] * s + out[1] * c])
            eye = np.array([target[0] + d[0] * dist, target[1] + d[1] * dist, target[2] + rise])
            with env.lock:
                _look_at(env, cam_id, eye, target)
            return env.render(CAM, W, H)

        image = shot(0.0)
        frames = [shot(math.radians(30) * math.sin(2 * math.pi * k / orbit_frames)) for k in range(orbit_frames)]
        return {"variant": variant, "layout": changed["layout"], "style": changed["style"], "objects": report,
                "changed": changed, "image": image, "frames": frames}  # fmt: skip
    finally:
        env.close()


def _font(size: int):
    from PIL import ImageFont

    for path in ("/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def caption(image: np.ndarray, title: str, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(image)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 30 + 18 * len(lines)], fill=(0, 0, 0))
    d.text((10, 6), title, fill=(255, 255, 255), font=_font(18))
    for i, line in enumerate(lines):
        d.text((10, 30 + 18 * i), line, fill=(200, 230, 255), font=_font(14))
    return np.asarray(img)


def text_panel(title: str, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), (24, 26, 32))
    d = ImageDraw.Draw(img)
    d.text((16, 14), title, fill=(255, 255, 255), font=_font(20))
    for i, line in enumerate(lines):
        d.text((16, 50 + 21 * i), line, fill=(210, 220, 235), font=_font(15))
    return np.asarray(img)


def describe(r: dict) -> list[str]:
    where = {}
    for o in r["objects"]:
        where.setdefault(f"{'in' if o['inside'] else 'on'} {o['fixture']}", []).append(o["object"])
    return [f"{r['variant']}  (layout {r['layout']}, style {r['style']}, {split_of(r['layout'])} split)"] + \
        [f"{', '.join(objs)} {place}" for place, objs in where.items()]


def main() -> int:
    import imageio.v2 as imageio

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job", default="fried_sausage")
    ap.add_argument("--orbit", type=int, default=36, help="video frames per scene")
    ap.add_argument("--panel", nargs="*", default=[], help="lines for the sheet's text panel")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tiles, video, meta = [], [], []
    for title, scene in SCENES:
        r = render_scene(a.job, Scene.from_dict(scene), 0, a.orbit)
        lines = describe(r)
        still = caption(r["image"], title, lines)
        name = f"scene_{r['variant']}_l{r['layout']:03d}.png"
        imageio.imwrite(a.out / name, still)
        tiles.append(still)
        video += [still] * 18 + [caption(f, title, lines) for f in r["frames"]]
        meta.append({"title": title, "image": str((a.out / name).resolve()), **{k: v for k, v in r.items() if k not in ("image", "frames")}})
        print(f"{title}: {lines}", flush=True)
    tiles.append(text_panel("dry run (free): fried_sausage valid on", a.panel or ["see dryrun.md"]))
    sheet = np.concatenate([np.concatenate(tiles[i : i + 3], axis=1) for i in (0, 3)], axis=0)
    imageio.imwrite(a.out / "contact_sheet.png", sheet)
    imageio.mimsave(a.out / "scenes.mp4", video, fps=12, macro_block_size=8)
    (a.out / "scenes.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {a.out / 'contact_sheet.png'} and {a.out / 'scenes.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
