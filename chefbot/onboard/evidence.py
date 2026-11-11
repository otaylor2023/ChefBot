"""Evidence episodes: the robot computer records its cameras and its state to its own disk while an episode is open,
and the laptop fetches an ended episode afterwards (the Wi-Fi link is the weak point: nothing is streamed during one).
docs/evidence.md.

On the robot (the onboard server's Recorder; ops in interface/transport/onboard.py):

    episode_begin(id, meta)   ~/chefbot_evidence/<id>/ is created and recording starts; an open episode is ended first
    episode_end(id, reason)   recording stops; the files are finished in the background (onboard_files.json last)

    <dir>/<id>/
      onboard.json            id, begin {wall, meta}, end {wall, t, reason}, config, counts, drops, video {name: ...}
      robot.jsonl             15 Hz: the robot's state as the onboard side knows it (ROBOT_FIELDS)
      events.jsonl            the robot side's events (client connected / gone, halts, timeouts, the disk filling)
      video/<cam>_rgb.mp4     ~10 Hz, H.264 (fragmented: readable even if the server dies mid-episode)
      video/<cam>_depth.mkv   ~10 Hz, 16-bit millimetres, FFV1 (lossless; one file, crash-tolerant)
      video/frames.jsonl      per recorded frame: t, camera, i (its index in the camera's videos), K, cam_to_driver_odom
      onboard_files.json      written last: every file's size and sha256 (the episode is finished; fetch verifies)

Recording never holds up the server: the state is sampled on its own thread, the cameras are read by their stream
threads (cameras.py; a client's frame request is answered from the stream), each frame goes through a bounded queue
to its camera's writer thread and ffmpeg processes, and a full queue drops the frame (counted) rather than wait. An
open episode outlives the client (a link drop): it ends on episode_end, the next begin, `max_s`, or `orphan_s` with no
client and no episode op.

On the laptop: fetch(id, robot_dir, dest) copies an ended episode over rsync (small files first, then video;
resumable), verifies it against onboard_files.json and optionally deletes the robot's copy.

Imports: the standard library, numpy and chefbot.interface only (it runs on the robot computer).
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shlex
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEFAULTS = {
    "dir": "~/chefbot_evidence",  # one folder per episode under it
    "state_hz": 15.0,  # robot.jsonl
    "camera_hz": 10.0,  # each camera's recorded frames
    "cameras": None,  # which to record (None: all the server has)
    "queue_frames": 10,  # per camera between its stream and its writer: a full queue drops the frame
    "max_s": 3600.0,  # an episode open this long is ended ("max_s")
    "orphan_s": 600.0,  # no client and no episode op for this long: ended ("orphaned")
    "min_free_gb": 2.0,  # less free disk than this: video stops (the state goes on)
    "ffmpeg": None,  # its path (None: on PATH, else imageio_ffmpeg's)
    "rgb_crf": 23,
    "rgb_preset": "veryfast",
    "nice": 10,  # the encoders' niceness (the arm's real-time loop shares the computer)
}
# robot.jsonl, what the onboard side knows (the laptop's host.jsonl adds run, step, flange_pose_odom, base_pose_odom)
ROBOT_FIELDS = ("t", "t_wall", "arm_q", "arm_qd", "arm_q_cmd", "arm_live", "base_pose_driver_odom", "base_velocity",
                "base_cmd", "base_driver_live", "mocap_pose", "gripper_width_m", "gripper_command", "grasp_success",
                "client")  # fmt: skip
FILES = "onboard_files.json"  # written last
ROBOT_META = "onboard.json"


def _round(v, n: int = 5):
    if v is None:
        return None
    if isinstance(v, (np.ndarray, list, tuple)):
        return [_round(x, n) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, (float, np.floating)):
        return round(float(v), n)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (bytes, bytearray)):
        return o.decode(errors="replace")
    return str(o)


def _dumps(o) -> str:
    return json.dumps(o, default=_jsonable)


def find_ffmpeg(configured: str | None = None) -> str | None:
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # the robot computer: `pip install imageio-ffmpeg` gives a static build

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


_ENCODERS: dict[str, set] = {}


def _encoders(ffmpeg: str) -> set:
    if ffmpeg not in _ENCODERS:
        try:
            out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
            _ENCODERS[ffmpeg] = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.startswith(" ")}
        except Exception:  # noqa: BLE001
            _ENCODERS[ffmpeg] = set()
    return _ENCODERS[ffmpeg]


def _planar(x: float, y: float, yaw: float) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def camera_pose(mount: dict | None, odom_pose, arm_q, arm_mount) -> np.ndarray | None:
    """A camera's pose in the base driver's odometry (OpenCV axes), as RealEnv.camera_pose places it: the base's
    odometry (its origin when the driver is down: an arm-only run), the mount, and for a flange camera the arm's
    measured joints through the arm's mount and the FR3's kinematics (interface/fr3.py)."""
    if not mount:
        return None
    W = _planar(*(odom_pose or (0.0, 0.0, 0.0))[:3])
    T = np.asarray(mount["T"], dtype=float)
    if mount.get("parent") == "base":
        return W @ T
    if mount.get("parent") == "flange" and arm_q is not None and arm_mount is not None:
        from chefbot.interface import fr3

        return W @ np.asarray(arm_mount, dtype=float) @ fr3.flange(np.asarray(arm_q, dtype=float)[:7]) @ T
    return None


# -- the robot side ----------------------------------------------------------------------------------------------


class _CameraWriter:
    """One camera's recorded frames: a bounded queue (drops when full), a writer thread, ffmpeg for RGB and depth."""

    def __init__(self, ep: "Episode", name: str):
        self.ep, self.name = ep, name
        self.q: queue.Queue = queue.Queue(maxsize=int(ep.cfg["queue_frames"]))
        self.due = 0.0  # when the next frame is due (camera_hz)
        self.offered = self.written = self.drops = self.errors = 0
        self.error: str | None = None
        self.size: tuple[int, int] | None = None
        self.rgb = self.depth = None  # ffmpeg processes (or None: the npz fallback)
        self.paths: dict[str, Path] = {}
        self.stopped_video = False
        self.thread = threading.Thread(target=self._run, name=f"evidence-{name}", daemon=True)
        self.thread.start()

    def offer(self, item) -> None:
        self.offered += 1
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.drops += 1

    def finish(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.thread.is_alive() and time.monotonic() < deadline:
            try:
                self.q.put(None, timeout=0.5)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=max(1.0, deadline - time.monotonic()))

    def _run(self) -> None:
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                if self.stopped_video:
                    continue
                try:
                    self._write(*item)
                except Exception as exc:  # noqa: BLE001  (a broken encoder: this camera's video stops, counted)
                    self.errors += 1
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.stopped_video = True
                    self.ep.event("video_error", camera=self.name, error=self.error)
        finally:
            self._close()

    def _open(self, h: int, w: int) -> None:
        cfg, video = self.ep.cfg, self.ep.dir / "video"
        ff = self.ep.recorder.ffmpeg
        hz = f"{float(cfg['camera_hz']):g}"
        if ff is None:  # no ffmpeg: compressed numpy per frame (bigger, slower; install ffmpeg)
            self.paths["frames"] = video / f"{self.name}_frames"
            self.paths["frames"].mkdir(parents=True, exist_ok=True)
            return
        nice = int(cfg.get("nice") or 0)
        pre = (lambda: os.nice(nice)) if nice and hasattr(os, "nice") else None
        log = open(video / f"{self.name}.ffmpeg.log", "ab")
        enc = _encoders(ff)
        if "libx264" in enc:
            rgb_codec = ["-c:v", "libx264", "-preset", str(cfg["rgb_preset"]), "-crf", str(cfg["rgb_crf"]), "-pix_fmt", "yuv420p"]
        else:
            rgb_codec = ["-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p"]
        head = [ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-s", f"{w}x{h}", "-r", hz]
        self.paths["rgb"] = video / f"{self.name}_rgb.mp4"
        self.paths["depth"] = video / f"{self.name}_depth.mkv"
        self.rgb = subprocess.Popen(head[:7] + ["-pix_fmt", "rgb24"] + head[7:] + ["-i", "-", *rgb_codec, "-g", str(int(2 * float(hz))),
                                    "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(self.paths["rgb"])],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, preexec_fn=pre)  # fmt: skip
        self.depth = subprocess.Popen(head[:7] + ["-pix_fmt", "gray16le"] + head[7:] + ["-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1",
                                      "-slices", "4", "-slicecrc", "1", str(self.paths["depth"])],
                                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, preexec_fn=pre)  # fmt: skip
        log.close()

    def _write(self, t: float, frame: dict, state: dict) -> None:
        rgb = np.ascontiguousarray(frame["rgb"], dtype=np.uint8)
        h, w = rgb.shape[:2]
        if self.size is None:
            self.size = (h, w)
            self._open(h, w)
        elif self.size != (h, w):
            raise ValueError(f"frame size changed {self.size} -> {(h, w)}")
        depth = frame.get("depth")
        mm = None if depth is None else np.clip(np.rint(np.asarray(depth, dtype=np.float32) * 1000.0), 0, 65535).astype("<u2")
        if mm is None:
            mm = np.zeros((h, w), dtype="<u2")
        if self.rgb is not None:
            self.rgb.stdin.write(rgb.tobytes())
            self.depth.stdin.write(np.ascontiguousarray(mm).tobytes())
        else:
            np.savez_compressed(self.paths["frames"] / f"{self.written:06d}.npz", rgb=rgb, depth_mm=mm)
        ep = self.ep
        pose = camera_pose(ep.mounts.get(self.name), state.get("odom_pose"), state.get("arm_q"), ep.arm_mount)
        K = frame.get("intrinsics")
        ep.frame_line({"t": round(t - ep.t0, 4), "camera": self.name, "i": self.written,
                       "K": None if K is None else _round(np.asarray(K), 3), "cam_to_driver_odom": _round(pose, 5),
                       "arm_q": _round(state.get("arm_q")), "odom_pose": _round(state.get("odom_pose")),
                       "state_age_s": round(state["_t"] - t, 4) if "_t" in state else None})  # fmt: skip
        self.written += 1

    def _close(self) -> None:
        for proc in (self.rgb, self.depth):
            if proc is None:
                continue
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                self.errors += 1


class Episode:
    """One open episode: its folder, the state sampler, a writer per camera."""

    def __init__(self, recorder: "Recorder", episode_id: str, meta: dict):
        self.recorder, self.id, self.cfg = recorder, episode_id, recorder.cfg
        self.dir = recorder.root / episode_id
        if self.dir.exists():
            raise FileExistsError(f"episode {episode_id!r} exists on the robot ({self.dir})")
        (self.dir / "video").mkdir(parents=True)
        self.meta = dict(meta or {})
        self.mounts: dict = {k: dict(v) for k, v in (self.meta.get("mounts") or {}).items()}
        self.arm_mount = self.meta.get("arm_mount")
        self.t0, self.wall0 = time.monotonic(), time.time()
        self.state = "recording"  # -> finishing -> finished
        self.end_info: dict | None = None
        self.rows = self.state_errors = 0
        self._lock = threading.Lock()
        self._robot = open(self.dir / "robot.jsonl", "w", buffering=1 << 16)
        self._frames = open(self.dir / "video" / "frames.jsonl", "w", buffering=1 << 16)
        self._events = open(self.dir / "events.jsonl", "w", buffering=1)
        self._stop = threading.Event()
        names = list(recorder.cameras.cameras) if self.cfg.get("cameras") is None else list(self.cfg["cameras"])
        if self.meta.get("cameras") is not None:
            names = [n for n in self.meta["cameras"] if n in recorder.cameras.cameras]
        self.writers = {n: _CameraWriter(self, n) for n in names}
        self._write_meta()
        self.event("begin", note=self.meta.get("note"))
        self._state_thread = threading.Thread(target=self._state_loop, name="evidence-state", daemon=True)
        self._state_thread.start()
        for n in names:
            recorder.cameras.stream(n, float(self.cfg["camera_hz"]), self._on_frame)

    # -- recording -----------------------------------------------------------------

    def t(self) -> float:
        return round(time.monotonic() - self.t0, 4)

    def event(self, kind: str, **detail) -> None:
        with self._lock:
            if not self._events.closed:
                self._events.write(_dumps({"t": self.t(), "t_wall": round(time.time(), 3), "kind": kind, **detail}) + "\n")

    def frame_line(self, row: dict) -> None:
        with self._lock:
            self._frames.write(_dumps(row) + "\n")

    def _on_frame(self, name: str, t: float, frame: dict) -> None:
        """A camera's stream thread: never blocks (a full queue drops the frame)."""
        w = self.writers.get(name)
        period = 1.0 / float(self.cfg["camera_hz"])
        if w is None or self._stop.is_set() or t < w.due - 0.3 * period:  # on schedule: a client's extra frames skipped
            return
        w.due = max(w.due + period, t + 0.5 * period)
        try:
            s = self.recorder.read_state()
            state = {"odom_pose": s.get("odom_pose"), "arm_q": s.get("arm_q"), "_t": time.monotonic()}
        except Exception:  # noqa: BLE001
            state = {}
        w.offer((t, frame, state))

    def _state_loop(self) -> None:
        period, due, last_flush, last_disk = 1.0 / float(self.cfg["state_hz"]), time.monotonic(), 0.0, 0.0
        rec = self.recorder
        while not self._stop.wait(max(0.0, due - time.monotonic())):
            now = time.monotonic()
            due = max(due + period, now)
            try:
                s = rec.read_state()
                robot = rec.robot
                row = {"t": round(now - self.t0, 4), "t_wall": round(time.time(), 3), "arm_q": _round(s.get("arm_q")),
                       "arm_qd": _round(s.get("arm_qd")), "arm_q_cmd": _round(getattr(robot, "arm_q_cmd", None)),
                       "arm_live": bool(s.get("arm_live")), "base_pose_driver_odom": _round(s.get("odom_pose")),
                       "base_velocity": _round(s.get("odom_velocity")), "base_cmd": _base_cmd(getattr(robot, "base_cmd", None), now),
                       "base_driver_live": bool(s.get("base_driver_live")), "mocap_pose": _round(s.get("mocap_pose")),
                       "gripper_width_m": _round(s.get("gripper_width")), "gripper_command": s.get("gripper_command"),
                       "grasp_success": s.get("grasp_success"), "client": rec.client_connected()}  # fmt: skip
                self._robot.write(_dumps(row) + "\n")
                self.rows += 1
            except Exception as exc:  # noqa: BLE001
                self.state_errors += 1
                if self.state_errors in (1, 10, 100):
                    self.event("state_error", error=f"{type(exc).__name__}: {exc}", n=self.state_errors)
            if now - last_flush > 1.0:
                last_flush = now
                with self._lock:
                    self._robot.flush()
                    self._frames.flush()
            if now - last_disk > 1.0:
                last_disk = now
                self._check_limits(now)

    def _check_limits(self, now: float) -> None:
        cfg, rec = self.cfg, self.recorder
        try:
            free_gb = shutil.disk_usage(self.dir).free / 1e9
        except OSError:
            free_gb = float("inf")
        if free_gb < float(cfg["min_free_gb"]) and not all(w.stopped_video for w in self.writers.values()):
            for w in self.writers.values():
                w.stopped_video = True
            self.event("disk_full", free_gb=round(free_gb, 2), detail="video stopped; the state goes on")
        if now - self.t0 > float(cfg["max_s"]):
            rec.end_async(self.id, "max_s")
        elif not rec.client_connected() and now - rec.last_activity > float(cfg["orphan_s"]):
            rec.end_async(self.id, "orphaned")

    def update_mounts(self, mounts: dict) -> None:
        for name, m in (mounts or {}).items():
            self.mounts[name] = dict(m)
        self.event("mounts", mounts=mounts)

    # -- ending --------------------------------------------------------------------

    def stop(self, reason: str) -> None:
        """Stop recording now; finish the files on a thread of their own."""
        with self._lock:
            if self.state != "recording":
                return
            self.state = "finishing"
        self.end_info = {"wall": round(time.time(), 3), "t": self.t(), "reason": reason}
        self.event("end", reason=reason)
        self._stop.set()
        for n in self.writers:
            self.recorder.cameras.unstream(n, self._on_frame)
        threading.Thread(target=self._finish, name="evidence-finish", daemon=True).start()

    def _finish(self) -> None:
        try:
            self._state_thread.join(timeout=5.0)
            for w in self.writers.values():
                w.finish()
            with self._lock:
                for f in (self._robot, self._frames, self._events):
                    f.close()
            self._write_meta()
            files = {}
            for p in sorted(self.dir.rglob("*")):
                if p.is_file() and p.name != FILES:
                    files[str(p.relative_to(self.dir))] = {"size": p.stat().st_size, "sha256": _sha256(p)}
            tmp = self.dir / (FILES + ".tmp")
            tmp.write_text(json.dumps({"id": self.id, "files": files}, indent=1))
            tmp.rename(self.dir / FILES)
        finally:
            self.state = "finished"

    # -- what it says ------------------------------------------------------------

    def counts(self) -> dict:
        streams = self.recorder.cameras.stream_counts() if hasattr(self.recorder.cameras, "stream_counts") else {}
        return {"robot_rows": self.rows, "state_errors": self.state_errors,
                "cameras": {n: {"frames": w.written, "offered": w.offered, "drops": w.drops, "errors": w.errors, "error": w.error,
                                "video_stopped": w.stopped_video, "stream": streams.get(n)}
                            for n, w in self.writers.items()}}  # fmt: skip

    def status(self) -> dict:
        return {"id": self.id, "state": self.state, "open": self.state == "recording", "dir": str(self.dir),
                "t": self.t() if self.end_info is None else self.end_info["t"], "begin_wall": round(self.wall0, 3),
                "end": self.end_info, **self.counts()}  # fmt: skip

    def _write_meta(self) -> None:
        cfg = self.cfg
        video = {}
        for n, w in self.writers.items():
            for kind, p in w.paths.items():
                if p.exists() and p.is_file():
                    video[f"{n}_{kind}"] = {"path": str(p.relative_to(self.dir)), "fps": float(cfg["camera_hz"]), "frames": w.written,
                                            "size": p.stat().st_size, "width_height": None if w.size is None else [w.size[1], w.size[0]],
                                            **({"units": "mm", "format": "gray16le ffv1"} if kind == "depth" else {})}  # fmt: skip
        meta = {"id": self.id, "host": socket.gethostname(), "begin": {"wall": round(self.wall0, 3), "meta": self.meta},
                "end": self.end_info,
                "config": {k: cfg[k] for k in ("state_hz", "camera_hz", "queue_frames", "max_s", "orphan_s")},
                "ffmpeg": self.recorder.ffmpeg, "cameras": list(self.writers), "counts": self.counts(), "video": video,
                "clock": "t: seconds since begin on the robot computer's monotonic clock; t_wall: its wall clock"}  # fmt: skip
        tmp = self.dir / (ROBOT_META + ".tmp")
        tmp.write_text(json.dumps(meta, indent=1, default=_jsonable))
        tmp.rename(self.dir / ROBOT_META)


def _base_cmd(cmd: dict | None, now: float):
    if not cmd:
        return None
    out = {k: _round(v) for k, v in cmd.items() if k != "t"}
    out["age_s"] = round(now - cmd["t"], 3) if "t" in cmd else None
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Recorder:
    """The onboard server's evidence recorder: at most one open episode. `read_state` is the server's (under its read
    lock), `cameras` its Cameras (or a getter of them), `robot` its RedisRobot (the last arm and base commands), `config` the onboard
    config's `evidence:` section (DEFAULTS)."""

    def __init__(self, read_state, cameras, config: dict | None = None, robot=None, client_connected=lambda: False):
        self.cfg = {**DEFAULTS, **(config or {})}
        self.root = Path(self.cfg["dir"]).expanduser()
        self.read_state, self._cameras, self.robot, self.client_connected = read_state, cameras, robot, client_connected
        self.ffmpeg = find_ffmpeg(self.cfg.get("ffmpeg"))
        self.current: Episode | None = None
        self.last: Episode | None = None
        self.last_activity = time.monotonic()
        self._lock = threading.Lock()

    @property
    def cameras(self):
        """The server's Cameras (`cameras` may be a getter: a stand-in robot swaps them after the server is built)."""
        return self._cameras() if callable(self._cameras) else self._cameras

    def handle(self, message: dict) -> dict | None:
        """An episode op (interface/transport/onboard.py) -> its reply (None for episode_mounts)."""
        from chefbot.interface.transport import onboard as P

        op, rid = message.get("op"), message.get("id")
        self.last_activity = time.monotonic()
        try:
            if op == P.EPISODE_MOUNTS:
                with self._lock:
                    if self.current is not None:
                        self.current.update_mounts(message.get("mounts") or {})
                return None
            if op == P.EPISODE_BEGIN:
                st = self.begin(str(message.get("episode")), message.get("meta") or {})
            elif op == P.EPISODE_END:
                st = self.end(message.get("episode"), str(message.get("reason") or "ended"))
            elif op == P.EPISODE_STATUS:
                st = self.status()
            else:
                raise ValueError(f"not an episode op: {op!r}")
            return {"type": P.EPISODE, "id": rid, "ok": True, "episode": st}
        except Exception as exc:  # noqa: BLE001  (told to the client; the server goes on)
            return {"type": P.EPISODE, "id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}", "episode": self.status()}

    def begin(self, episode_id: str, meta: dict) -> dict:
        if not SAFE_ID.match(episode_id or ""):
            raise ValueError(f"an episode id is [A-Za-z0-9._-] (at most 128), not {episode_id!r}")
        with self._lock:
            if (self.root / episode_id).exists():  # before ending the open one: a refused begin changes nothing
                raise FileExistsError(f"episode {episode_id!r} exists on the robot ({self.root / episode_id})")
            if self.current is not None:
                self.current.stop(f"superseded by {episode_id}")
                self.last, self.current = self.current, None
            self.root.mkdir(parents=True, exist_ok=True)
            self.current = Episode(self, episode_id, meta)
            print(f"[onboard] evidence: episode {episode_id} recording to {self.current.dir}", flush=True)
            return self.current.status()

    def end(self, episode_id: str | None, reason: str = "ended") -> dict:
        with self._lock:
            ep = self.current
            if ep is None:
                if self.last is not None and episode_id in (None, self.last.id):
                    return self.last.status()  # already ended (a repeat): its status
                raise LookupError(f"no open episode{f' {episode_id!r}' if episode_id else ''}")
            if episode_id is not None and episode_id != ep.id:
                raise LookupError(f"the open episode is {ep.id!r}, not {episode_id!r}")
            ep.stop(reason)
            self.last, self.current = ep, None
            print(f"[onboard] evidence: episode {ep.id} ended ({reason})", flush=True)
            return ep.status()

    def end_async(self, episode_id: str, reason: str) -> None:
        """End from inside the recorder (a timeout): on a thread, so the caller's thread can be joined."""
        threading.Thread(target=lambda: self._end_quiet(episode_id, reason), daemon=True).start()

    def _end_quiet(self, episode_id: str, reason: str) -> None:
        try:
            self.end(episode_id, reason)
        except LookupError:
            pass

    def status(self) -> dict:
        ep = self.current or self.last
        return {"open": self.current is not None, "dir": str(self.root), "ffmpeg": self.ffmpeg,
                **({"episode": ep.status()} if ep is not None else {"episode": None})}  # fmt: skip

    def event(self, kind: str, **detail) -> None:
        """A robot-side event (a client connected or gone, a halt) into the open episode's events.jsonl."""
        ep = self.current
        if ep is not None:
            ep.event(kind, **detail)

    def close(self, reason: str = "server shutdown", wait_s: float = 60.0) -> None:
        ep = self.current
        if ep is not None:
            self._end_quiet(ep.id, reason)
        ep = ep or self.last
        deadline = time.monotonic() + wait_s
        while ep is not None and ep.state != "finished" and time.monotonic() < deadline:
            time.sleep(0.05)


# -- the laptop side: fetch --------------------------------------------------------------------------------------


class NotReady(RuntimeError):
    """The episode hasn't been finished on the robot yet (no onboard_files.json)."""


def _remote(host: str | None, rsh: str, args: list[str], timeout_s: float = 60.0) -> subprocess.CompletedProcess:
    cmd = args if host is None else [*shlex.split(rsh), host, " ".join(shlex.quote(a) for a in args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)


def fetch(episode_id: str, robot_dir: str, dest, host: str | None = "tidybot01", rsh: str = "ssh", video: bool = True,
          delete: bool = False, wait_s: float = 0.0, rsync: str = "rsync", timeout_s: float = 3600.0, log=print) -> dict:  # fmt: skip
    """Copy an ended episode from the robot computer into `dest` (its laptop folder: the robot's files land beside the
    laptop's commands.jsonl / events.jsonl): the small files first, then the video (video=False: the small files only).
    rsync with --partial: an interrupted fetch resumes where it stopped (run it again). Verified against
    onboard_files.json (sizes and sha256); delete=True then removes the robot's copy (the only write on the robot).
    host: the ssh host (the user's own ssh setup; rsh e.g. "sshpass -e ssh" with SSHPASS set), None: robot_dir is a
    local path (tests, a realsim on this machine). wait_s: how long to wait for the robot to finish the files."""
    if not SAFE_ID.match(episode_id or ""):
        raise ValueError(f"not an episode id: {episode_id!r}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    src_dir = f"{str(robot_dir).rstrip('/')}/{episode_id}"
    if host is not None and (src_dir == "~" or src_dir.startswith("~/")):
        # The remote commands are quoted (_remote), so a "~" would reach the robot literally: relative to its home
        # instead, where ssh and rsync start (2026-11-11: every fetch said "not finished" for ~/chefbot_evidence)
        src_dir = src_dir[2:] if src_dir.startswith("~/") else "."
    src = f"{src_dir}/" if host is None else f"{host}:{src_dir}/"
    deadline = time.monotonic() + wait_s
    while True:
        ready = (Path(src_dir).expanduser() / FILES).exists() if host is None else _remote(host, rsh, ["test", "-f", f"{src_dir}/{FILES}"]).returncode == 0
        if ready:
            break
        if time.monotonic() >= deadline:
            raise NotReady(f"episode {episode_id} isn't finished on the robot ({src_dir}/{FILES} missing)")
        time.sleep(1.0)
    if host is None:
        src = f"{Path(src_dir).expanduser()}/"
    base = [rsync, "-a", "--partial", "--timeout=120"] + ([] if host is None else ["-e", rsh])
    t0 = time.monotonic()
    _rsync(base + ["--exclude", "video/", src, f"{dest}/"], timeout_s)
    log(f"[evidence] {episode_id}: small files in {dest} ({time.monotonic() - t0:.1f} s)")
    if not video:
        return {"id": episode_id, "dest": str(dest), "video": False, "verified": False}
    _rsync(base + [src, f"{dest}/"], timeout_s)
    files = json.loads((dest / FILES).read_text())["files"]
    bad = []
    for rel, want in files.items():
        p = dest / rel
        if not p.is_file() or p.stat().st_size != want["size"] or _sha256(p) != want["sha256"]:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"episode {episode_id}: {len(bad)} file(s) differ from the robot's after the copy: {bad[:5]} (fetch again)")
    total = sum(f["size"] for f in files.values())
    log(f"[evidence] {episode_id}: {len(files)} files, {total / 1e6:.1f} MB verified ({time.monotonic() - t0:.1f} s)")
    deleted = False
    if delete:
        if host is None:
            shutil.rmtree(Path(src_dir).expanduser())
        else:
            r = _remote(host, rsh, ["rm", "-rf", "--", src_dir])
            if r.returncode != 0:
                raise RuntimeError(f"deleting the robot's copy failed: {r.stderr.strip()}")
        deleted = True
    (dest / ".fetched").write_text(json.dumps({"t_wall": round(time.time(), 3), "bytes": total, "deleted_on_robot": deleted}))
    return {"id": episode_id, "dest": str(dest), "files": len(files), "bytes": total, "verified": True, "deleted": deleted}


def _rsync(cmd: list[str], timeout_s: float) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"rsync failed ({r.returncode}): {r.stderr.strip()[-500:]}")


def robot_rows(ep_dir) -> list[dict]:
    """The episode's robot.jsonl (the robot's 15 Hz rows) joined with the laptop's host.jsonl (RealHost's control
    steps: run, step, flange_pose_odom, base_pose_odom, the layer's gripper_command), each robot row taking the latest
    host row at or before its t (the two clocks start at begin, ~one link latency apart): the evidence format's
    robot.jsonl."""
    ep_dir = Path(ep_dir)
    rows = [json.loads(l) for l in (ep_dir / "robot.jsonl").read_text().splitlines() if l.strip()]
    hp = ep_dir / "host.jsonl"
    host = [json.loads(l) for l in hp.read_text().splitlines() if l.strip()] if hp.exists() else []
    host.sort(key=lambda r: r.get("t") or 0.0)
    out, j, last = [], 0, None
    for r in rows:
        while j < len(host) and (host[j].get("t") or 0.0) <= r["t"]:
            last, j = host[j], j + 1
        merged = dict(r)
        merged["run"] = last.get("run") if last else None
        merged["step"] = last.get("step") if last else None
        for k in ("flange_pose_odom", "base_pose_odom", "layer_gripper_command"):
            merged[k] = last.get(k) if last else None
        out.append(merged)
    return out
