"""Local decision channel for an operator or supervising agent. One reply per request."""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from pathlib import Path
import tempfile
import time
import uuid

import imageio.v3 as iio


def validate_pixel(request, camera, pixel):
    size = request.get("image_sizes", {}).get(camera)
    if not size or pixel is None or len(pixel) != 2 or not all(type(i) is int for i in pixel):
        raise ValueError("select a camera and two integer image coordinates")
    u, v = pixel
    if not (0 <= u < size[0] and 0 <= v < size[1]):
        raise ValueError("pixel outside the selected image")


def click_pixel(folder, camera):
    import cv2

    window = "Click the center of a clear placement spot (Esc cancels)"
    frame = iio.imread(folder / f"{camera}.png")
    selected = []
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(window, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        def clicked(event, x, y, flags, userdata):
            if event == cv2.EVENT_LBUTTONDOWN:
                selected.extend([x, y])
        cv2.setMouseCallback(window, clicked)
        while not selected:
            if cv2.waitKey(50) == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return selected
    finally:
        cv2.destroyWindow(window)


def confirm_images(folder, request):
    import cv2

    frames = [cv2.cvtColor(iio.imread(folder / name), cv2.COLOR_RGB2BGR) for name in request["images"]]
    height = min(f.shape[0] for f in frames)
    strip = np.hstack([cv2.resize(f, (round(f.shape[1]*height/f.shape[0]), height)) for f in frames])
    print(request["question"], flush=True)
    window = "Inspect camera views - Enter to approve, Esc to hold"
    cv2.imshow(window, strip)
    try:
        while True:
            key = cv2.waitKey(50)
            if key in (10, 13):
                return "approve"
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return "return"
    finally:
        cv2.destroyWindow(window)


def submit(folder, action, offset=None, *, camera=None, pixel=None):
    folder = Path(folder)
    request = json.loads((folder / "request.json").read_text())
    if (folder / "closed").exists() or action not in request["actions"]:
        raise ValueError("request closed or action unavailable")
    reply = {"request_id": request["request_id"], "action": action}
    if action == "point":
        validate_pixel(request, camera, pixel)
        reply.update(camera=camera, pixel=list(pixel))
    elif camera is not None or pixel is not None:
        raise ValueError("image coordinates require the point action")
    if action == "reposition":
        if offset is None or len(offset) != 2 or not 0 < math.hypot(*offset) <= .03:
            raise ValueError("specify a nonzero odom XY offset of at most 0.03 m")
        reply["offset_xy_m"] = list(offset)
    elif offset is not None:
        raise ValueError("offset is only valid for reposition")
    # Publish a complete reply atomically. A competing reviewer cannot replace it.
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as f:
        json.dump(reply, f)
    try:
        os.link(f.name, folder / "reply.json")
    finally:
        os.unlink(f.name)


def wait_for_review(host, out, question, actions, cameras, deadline, step_limit, reviewer=None):
    request_id = uuid.uuid4().hex
    folder = Path(out) / "reviews" / request_id
    folder.mkdir(parents=True, mode=0o700)
    picker = None
    try:
        images = []
        frames = host.rgbd(cameras)
        for name, cam in frames.items():
            path = folder / f"{name}.png"
            iio.imwrite(path, cam["rgb"])
            images.append(path.name)
        if not images:
            raise RuntimeError("review requires a current camera frame")
        request = {"request_id": request_id, "question": question, "actions": actions,
                   "images": images, "state": host.proprio(), "created_at": time.time()}
        if "point" in actions:
            request["image_sizes"] = {k: list(v["rgb"].shape[1::-1]) for k, v in frames.items()}
        temp = folder / "request.tmp"
        temp.write_text(json.dumps(request, indent=2))
        temp.replace(folder / "request.json")
        print(f"[review] {question}\n[review] {folder / 'request.json'}", flush=True)
        if reviewer is not None:
            decision = reviewer(folder, request)
            submit(folder, decision["action"], decision.get("offset_xy_m"), camera=decision.get("camera"), pixel=decision.get("pixel"))
        elif "point" in actions and getattr(host, "point_window", False):
            picker = subprocess.Popen([sys.executable, "-m", "chefbot.runtime.review", str(folder), "point",
                                       "--camera", cameras[0]])
        elif getattr(host, "point_window", False) and set(actions) == {"approve", "return"}:
            picker = subprocess.Popen([sys.executable, "-m", "chefbot.runtime.review", str(folder), "inspect"])
        while time.time() < deadline and (step_limit is None or host.step_count < step_limit):
            if host.fault is not None:
                raise RuntimeError(f"robot halted during review: {host.fault}")
            file = folder / "reply.json"
            if file.exists():
                reply = json.loads(file.read_text())
                if reply["request_id"] != request_id or reply["action"] not in actions:
                    raise ValueError("invalid review decision")
                if reply["action"] == "point":
                    camera, pixel = reply["camera"], reply["pixel"]
                    validate_pixel(request, camera, pixel)
                    frame = frames[camera]
                    T = np.asarray(frame["cam_to_odom"])
                    direction = T[:3, :3] @ np.linalg.solve(frame["K"], [*pixel, 1.])
                    reply.update(origin=T[:3, 3].tolist(), direction=direction.tolist())
                    d = frame.get("depth")
                    z = float(d[pixel[1], pixel[0]]) if d is not None else 0.
                    reply["depth_m"] = z if np.isfinite(z) and z > 0 else None
                return reply
            time.sleep(.2)
        raise TimeoutError("episode budget expired during review")
    finally:
        (folder / "closed").touch()
        if picker is not None and picker.poll() is None:
            picker.terminate()
            picker.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="review request directory printed by the runner")
    parser.add_argument("action", choices=["approve", "retry", "reposition", "return", "retract_empty", "point", "inspect"])
    parser.add_argument("--offset", nargs=2, type=float, metavar=("ODOM_X_M", "ODOM_Y_M"))
    parser.add_argument("--camera", choices=["pole", "wrist"])
    parser.add_argument("--pixel", nargs=2, type=int, metavar=("U", "V"))
    args = parser.parse_args()
    if args.action == "inspect":
        request = json.loads((args.folder / "request.json").read_text())
        if set(request["actions"]) != {"approve", "return"}:
            parser.error("inspect requires an approve/return review")
        args.action = confirm_images(args.folder, request)
    if args.action == "point" and args.pixel is None:
        args.camera = args.camera or "pole"
        request = json.loads((args.folder / "request.json").read_text())
        validate_pixel(request, args.camera, [0, 0])
        args.pixel = click_pixel(args.folder, args.camera)
        if args.pixel is None:
            submit(args.folder, "return")
            sys.exit(0)
    submit(args.folder, args.action, args.offset, camera=args.camera, pixel=args.pixel)
