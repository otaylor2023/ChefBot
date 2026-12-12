"""./robot look: the wrist and pole cameras' frames, saved (images/NN_<camera>.png and NN_<camera>_depth.png), and each
camera's depth (metres), intrinsics and pose with the base's, for ./robot point (checkpoints/<camera>.npz); returns each
camera's position and how much of its depth is valid. Nothing moves."""

import numpy as np


def run(robot):
    obs = robot.observe(["wrist", "pole"])
    out = {}
    for name, cam in obs["cameras"].items():
        robot.save_image(name, cam["rgb"])
        d = cam.get("depth")
        if d is not None:
            v = np.clip(np.asarray(d, float), 0, 2.0) / 2.0
            img = np.where(np.asarray(d) > 0, 60 + 190 * (1 - v), 0).astype(np.uint8)
            robot.save_image(name + "_depth", np.repeat(img[..., None], 3, axis=-1))
        T = np.asarray(cam["cam_to_odom"])
        out[name] = {"position_odom": np.round(T[:3, 3], 3).tolist(),
                     "depth_valid": None if d is None else round(float((np.asarray(d) > 0).mean()), 2)}
    p = obs["proprio"]
    for name, cam in obs["cameras"].items():
        if cam.get("depth") is not None:
            robot.save_checkpoint(name, depth=np.nan_to_num(np.asarray(cam["depth"], float)), K=np.asarray(cam["K"], float),
                                  cam_to_odom=np.asarray(cam["cam_to_odom"], float),
                                  base_pose_odom=np.asarray(p["base_pose_odom"], float))
    return {"ok": True, "reason": "looked", "cameras": out, "base_pose_odom": np.round(p["base_pose_odom"], 3).tolist(),
            "gripper_width_m": round(float(p["gripper_width_m"]), 4)}
