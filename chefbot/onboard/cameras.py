"""The RealSense cameras, one aligned RGB-D frame on request.

A run's client holds them all open (`hold`: opened once, at its start) until it goes (`close`), so a frame never waits
on a camera starting up and none closes mid-run; with no run they are closed (free for the robot-side tools), except
while an evidence episode streams one. A request with no run opens just that camera. Images go out as they are; the
camera's pose is the other side's to work out (from its mount and the robot's state at the frame's capture).
"""

from __future__ import annotations

import threading
import time

import numpy as np


class Camera:
    def __init__(self, name: str, serial: str, width: int = 640, height: int = 480, fps: int = 15, warmup_frames: int = 5):
        self.name, self.serial = name, str(serial)
        self.width, self.height, self.fps, self.warmup_frames = width, height, fps, warmup_frames
        self._pipeline = None
        self._align = None
        self._depth_scale = 0.001
        self._intrinsics: np.ndarray | None = None
        self.last_used = 0.0
        self.failures = 0  # grabs failed in a row (reopened each time; the device reset after RESET_AFTER)

    @property
    def open(self) -> bool:
        return self._pipeline is not None

    RESET_AFTER = 2

    def grab(self) -> dict:
        """A frame; a stream that fails is closed so the next grab opens it again, and after RESET_AFTER failures in a
        row the camera itself is reset (2026-11-18: the D405 stalled, "Frame didn't arrive within 5000", and every
        retry waited on the same dead stream until the server restarted)."""
        try:
            frame = self._grab()
        except Exception:
            self.failures += 1
            self.close()
            if self.failures >= self.RESET_AFTER:
                self.failures = 0
                self._hardware_reset()
            raise
        self.failures = 0
        return frame

    def _hardware_reset(self) -> None:
        import pyrealsense2 as rs

        try:
            for dev in rs.context().query_devices():
                if dev.get_info(rs.camera_info.serial_number) == self.serial:
                    dev.hardware_reset()  # it drops off USB and comes back in a few seconds
                    time.sleep(3.0)
                    return
        except Exception:  # noqa: BLE001  (a reset that fails: the next grab tries again)
            pass

    def _grab(self) -> dict:
        import pyrealsense2 as rs  # only on the robot computer

        if self._pipeline is None:
            pipeline, config = rs.pipeline(), rs.config()
            config.enable_device(self.serial)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            profile = pipeline.start(config)
            self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self._intrinsics = np.array([[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]])
            self._align = rs.align(rs.stream.color)
            self._pipeline = pipeline
            for _ in range(self.warmup_frames):  # auto exposure settles
                pipeline.wait_for_frames()
        frames = self._align.process(self._pipeline.wait_for_frames())
        self.last_used = time.monotonic()
        return {
            "rgb": np.asanyarray(frames.get_color_frame().get_data()).copy(),
            "depth": np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self._depth_scale,
            "intrinsics": self._intrinsics.copy(),
        }

    def close(self) -> None:
        if self._pipeline is not None:
            pipeline, self._pipeline = self._pipeline, None
            try:
                pipeline.stop()
            except Exception:  # noqa: BLE001  (a stalled pipeline may not stop cleanly: it's dropped either way)
                pass


class _Stream:
    """A camera grabbed continuously on its own thread while an evidence episode records it: about `hz` frames a
    second (more when a client asks), each handed to the listeners (which must not block) and kept as the latest, so a
    client's request is answered by the next frame without a second reader on the camera."""

    def __init__(self, name: str, camera, lock: threading.Lock, hz: float):
        self.name, self.camera, self.lock, self.period = name, camera, lock, 1.0 / hz
        self.cond = threading.Condition()
        self.latest: tuple[float, dict] | None = None
        self.waiting = 0
        self.listeners: list = []
        self.frames = self.errors = 0
        self.last_error: str | None = None
        self.stopped = False
        self.thread = threading.Thread(target=self._run, name=f"onboard-stream-{name}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        due = time.monotonic()
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.stopped or self.waiting > 0 or time.monotonic() >= due,
                                   timeout=max(0.0, due - time.monotonic()))  # fmt: skip
                if self.stopped:
                    return
            try:
                with self.lock:
                    frame = self.camera.grab()
            except Exception as exc:  # a camera that fails keeps being retried, slowly; counted
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                with self.cond:
                    self.cond.wait_for(lambda: self.stopped, timeout=1.0)
                continue
            t = time.monotonic()
            self.frames += 1
            with self.cond:
                self.latest = (t, frame)
                self.cond.notify_all()
            for listener in list(self.listeners):
                try:
                    listener(self.name, t, frame)
                except Exception:  # noqa: BLE001  (a listener's bug never stops the camera)
                    self.errors += 1
            now = time.monotonic()
            due = max(due + self.period, now) if now >= due else due  # behind: the next one at once

    def next_frame(self, timeout_s: float = 5.0) -> dict:
        t_asked = time.monotonic()
        with self.cond:
            self.waiting += 1
            self.cond.notify_all()
            try:
                if not self.cond.wait_for(lambda: self.latest is not None and self.latest[0] > t_asked, timeout_s):
                    raise TimeoutError(f"camera {self.name!r}: no frame in {timeout_s} s ({self.last_error or 'still opening?'})")
                return self.latest[1]
            finally:
                self.waiting -= 1

    def stop(self, join: bool = True) -> None:
        """Stop; join=False returns at once (a grab under way, even a camera still opening, finishes on its own: the
        camera's lock keeps the next reader off until then), so an episode op never waits on a camera."""
        with self.cond:
            self.stopped = True
            self.cond.notify_all()
        if join:
            self.thread.join(timeout=5.0)


class Cameras:
    """The robot's cameras by name, from the onboard config's `cameras:` list. Each has its own lock (a slow camera
    never holds up the other). While streamed (an evidence episode: `stream`), a camera is read by its stream's thread
    alone and requests are answered from it; it isn't closed when the client goes. `held`: a run's client holds them
    open (hold); an episode's stream that ends with none closes its camera."""

    def __init__(self, specs: list[dict], idle_s: float | None = None, cameras: dict | None = None):
        """idle_s: ignored (cameras no longer close when idle; kept for older callers)."""
        self.cameras = cameras if cameras is not None else {
            s["name"]: Camera(s["name"], s["serial"], s.get("width", 640), s.get("height", 480), s.get("fps", 15)) for s in specs}  # fmt: skip
        self._locks: dict[str, threading.Lock] = {}
        self._streams: dict[str, _Stream] = {}
        self._streams_lock = threading.Lock()
        self.held = False  # a run's client holds every camera open
        self.open_errors: dict[str, str] = {}  # the last hold's cameras that wouldn't open

    def _lock(self, name: str) -> threading.Lock:
        return self._locks.setdefault(name, threading.Lock())

    def grab(self, name: str) -> dict:
        if name not in self.cameras:
            raise KeyError(f"no camera {name!r} (have: {sorted(self.cameras)})")
        stream = self._streams.get(name)
        if stream is not None:
            return stream.next_frame()
        with self._lock(name):
            return self.cameras[name].grab()

    def hold(self, cancelled=lambda: False) -> None:
        """A run's client holds every camera open: each opened now (one failing doesn't stop the others; it is
        retried on its next request), none closed until close(). `cancelled()` true (the client already gone) stops
        it before the next camera, so none is left open after the client's close."""
        self.held = True
        for name, camera in self.cameras.items():
            with self._lock(name):
                if cancelled():
                    self.held = False  # the client's close may have run before this hold began
                    return
                if name in self._streams or getattr(camera, "open", False):
                    continue
                try:
                    camera.grab()  # starts it (and its auto exposure settles)
                    self.open_errors.pop(name, None)
                except Exception as exc:  # noqa: BLE001
                    self.open_errors[name] = f"{type(exc).__name__}: {exc}"
                    print(f"[onboard] camera {name!r} didn't open: {self.open_errors[name]}", flush=True)

    # -- streams (evidence episodes) ---------------------------------------------

    def stream(self, name: str, hz: float, listener) -> None:
        """Grab `name` continuously at about `hz`, each frame to listener(name, t_monotonic, frame) (it must not block)."""
        if name not in self.cameras:
            raise KeyError(f"no camera {name!r} (have: {sorted(self.cameras)})")
        with self._streams_lock:
            if name not in self._streams:
                self._streams[name] = _Stream(name, self.cameras[name], self._lock(name), hz)
            self._streams[name].listeners.append(listener)

    def unstream(self, name: str, listener) -> None:
        with self._streams_lock:
            stream = self._streams.get(name)
            if stream is None:
                return
            if listener in stream.listeners:
                stream.listeners.remove(listener)
            if stream.listeners:
                return
            del self._streams[name]
        if self.held:
            stream.stop(join=False)  # the run's: stays open
            return

        def close_after() -> None:  # no run holds it: closed once its stream's thread is done with it
            stream.stop()
            with self._lock(name):
                if not self.held and name not in self._streams:
                    self.cameras[name].close()

        threading.Thread(target=close_after, name=f"onboard-unstream-{name}", daemon=True).start()

    def stream_counts(self) -> dict:
        return {n: {"frames": s.frames, "errors": s.errors, "last_error": s.last_error} for n, s in list(self._streams.items())}

    # -- closing -----------------------------------------------------------------

    def close(self, streamed: bool = True) -> None:
        """Close the cameras (the run's hold ends); streamed=False leaves the streamed ones (an episode still
        recording) open."""
        self.held = False
        if streamed:
            with self._streams_lock:
                streams, self._streams = list(self._streams.values()), {}
            for stream in streams:
                stream.stop()
        for name, camera in self.cameras.items():
            if name in self._streams:
                continue
            with self._lock(name):
                camera.close()
