"""The world an agent episode runs in: one FR3 episode host (its robot layer underneath) and a world thread that keeps
the robot going at 15 Hz, as the real robot lives, whatever the programs do. The world never pauses: while anyone
thinks, waits on a model or on another program, the robot holds its last command and time goes on.

    world = World(host)                       # host.start(task, seed) or host.start_here() first
    world.act(rows, "whole")                  # chefbot-v1 rows, one control step each, as the world reaches them
    world.proprio(); world.rgbd(names)        # the robot's state and cameras now
    world.actions                             # tick-v1's action handles (actions.py), composed into rows
    world.hold_here()                         # hold where the robot is now (a cancelled program's robot)
    world.link                                # "online", "halted" (the robot layer refused a command: held until
                                              # reset) or "offline" (the robot dropped off: held, the runtime waits
                                              # for it to come back)
    world.stop()

Every host the same way: a stepped simulator (SimHost: the MuJoCo trainsim) is stepped by this thread at 15 Hz against
the wall clock (if it can't keep up, it runs behind, never skipping a step: `lag_s`); a real-time host (RealHost: the
real robot, behind its onboard server) runs its own control thread, and this thread follows it, one step
per control step it takes. The safety floor is the host's robot layer (chefbot/host): a fault there (SafetyStop, a base
stop) halts the robot, and this world keeps going with the robot holding.

Rendering: a simulator's cameras render on one thread, the one that pumps `render_jobs` (the episode's main thread:
an OpenGL context belongs to its thread, and macOS wants the main one), with the world held for the moment it takes.
"""

from __future__ import annotations

import collections
import contextlib
import queue
import threading
import time

import numpy as np

from . import hosts
from .actions import Actions

HZ = 15.0


class _Item:
    __slots__ = ("row", "mode", "done", "recs", "error", "left")

    def __init__(self, n: int):
        self.done, self.recs, self.error, self.left = threading.Event(), [], None, n


class World:
    def __init__(self, host, on_step=None, record: bool = False, render_on_main: bool | None = None, log=print):
        self.host, self.on_step, self.log = host, on_step, log
        self.realtime = bool(getattr(host, "realtime", False))
        self.lock = threading.RLock()  # every use of the host goes through here (held())
        self._count = threading.Lock()
        self._waiting = 0  # requests waiting for the lock: the world thread lets them in between steps
        self.history: list[dict] = []
        self.hold, self.hold_mode = host.hold_row(), "whole"
        self._queue: collections.deque = collections.deque()  # (row, mode, _Item)
        self._cv = threading.Condition()
        self._stepped = threading.Condition()
        self._stop = threading.Event()
        self.steps, self.lag_s, self.max_lag_s, self.last_step_ms = 0, 0.0, 0.0, 0.0
        self.actions = Actions(host)
        self.link, self.link_reason, self.t_offline = "online", None, None
        self.on_link = None  # fn(link, reason): the episode tells the programs
        self.record = bool(record) and hasattr(getattr(host, "env", None), "data")
        self.snapshots: list = []
        self.render_on_main = (not self.realtime) if render_on_main is None else render_on_main
        self.render_jobs: queue.Queue = queue.Queue()
        self._main = threading.current_thread()
        self.t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="world", daemon=True)
        self._thread.start()

    # -- the world thread ------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.realtime:
                due = self.t0 + (self.steps + 1) / HZ
                now = time.monotonic()
                if now < due and self._stop.wait(due - now):
                    break
            if self.link == "offline":
                self._offline_step()
                continue
            with self._cv:
                entry = self._queue.popleft() if self._queue else None
            t_begin = time.monotonic()
            fault = None
            with self.lock:
                acting = entry is None and self.actions.engaged and self.link == "online"
                if acting:
                    row, mode = self.actions.command()
                else:
                    row, mode = (entry[0], entry[1]) if entry else (self.hold, self.hold_mode)
                try:
                    rec = self.host.step(row, mode)
                except Exception as e:  # noqa: BLE001  (RobotFault: halted; or the link lost)
                    rec, fault = None, e
                if fault is None and acting:
                    self.actions.update(rec, (self.steps + 1) / HZ)
                meas = self.host.measure()
                self.history.append(meas)
                if self.record and self.steps % 3 == 0:
                    self.snapshots.append(self.host.env.data.qpos.copy())
            self.last_step_ms = 1000 * (time.monotonic() - t_begin)
            t_yield = time.monotonic() + 0.1
            while self._waiting > 0 and time.monotonic() < t_yield:  # a lagging world never sleeps: let requests in
                time.sleep(0.0005)
            if fault is not None:
                self._faulted(fault)
                if self.realtime:  # a halted real host refuses at once: let a control period pass
                    self._stop.wait(1.0 / HZ)
            self.steps += 1
            with self._stepped:
                self._stepped.notify_all()
            if self.realtime:
                self.lag_s = 0.0
            else:
                self.lag_s = max(0.0, time.monotonic() - (self.t0 + self.steps / HZ))
                self.max_lag_s = max(self.max_lag_s, self.lag_s)
            if entry is not None:
                item = entry[2]
                if fault is None:
                    self.hold, self.hold_mode = row, mode
                    item.recs.append(rec)
                else:
                    item.error = self.link_reason
                item.left -= 1
                if item.left <= 0 or fault is not None:
                    item.done.set()
            if self.on_step:
                self.on_step(row, mode, rec, entry is None and not acting, meas)

    def _offline_step(self) -> None:
        """The robot is offline: time goes on (one control period), and the world looks for it to come back."""
        self._stop.wait(1.0 / HZ)
        with self.held():
            back = hosts.link_back(self.host)
            if back:
                try:
                    hosts.resume(self.host)
                    self.hold, self.hold_mode = self.host.hold_row(), "whole"
                except Exception as e:  # noqa: BLE001
                    self.log(f"[world] the robot answers again but didn't resume: {type(e).__name__}: {e}")
                    back = False
        self.steps += 1
        with self._stepped:
            self._stepped.notify_all()
        if back:
            gone = time.monotonic() - (self.t_offline or time.monotonic())
            self.link, self.link_reason, self.t_offline = "online", None, None
            if self.on_link:
                self.on_link("online", f"back after {gone:.1f} s")

    def _faulted(self, e: BaseException) -> None:
        offline = hosts.link_lost(self.host, e)
        status = "offline" if offline else "halted"
        if self.link == status:
            return
        self.link, self.link_reason = status, f"robot {status}: {hosts.fault_text(e)}"
        if offline:
            self.t_offline = time.monotonic()
        with self.held():
            self.actions.cancel_all(self.time_s, status, status="failed")
            self.actions.disengage()
        self._drop_queue()
        if self.on_link:
            self.on_link(status, self.link_reason)

    # -- what programs use -----------------------------------------------------------

    @contextlib.contextmanager
    def held(self):
        """The host to oneself for a moment (the world thread waits between steps: it never starves a request)."""
        with self._count:
            self._waiting += 1
        try:
            self.lock.acquire()
        finally:
            with self._count:
                self._waiting -= 1
        try:
            yield
        finally:
            self.lock.release()

    @property
    def time_s(self) -> float:
        return self.steps / HZ

    def act(self, rows, mode: str, until=None) -> tuple[list[dict], str | None]:
        """Run the rows, one per control step, as the world reaches them; blocks until the last has run (or `until()`
        turns true: the caller lost the robot, or the robot halted or went offline). Returns each step's record and
        the error, if any ("robot halted: ...", "robot offline: ...")."""
        if self.link != "online":
            return [], self.link_reason
        item = _Item(len(rows))
        with self.held():
            if self.actions.engaged:  # a blocking act takes over from any running actions
                self.actions.cancel_all(self.time_s, "a blocking act took over")
                self.actions.disengage()
        with self._cv:
            for r in rows:
                self._queue.append(([float(v) for v in r], mode, item))
        while not item.done.wait(0.05):
            if (until is not None and until()) or self._stop.is_set():
                self._drop_queue(item)
                break
        return item.recs, item.error

    def _drop_queue(self, item: _Item | None = None) -> None:
        """Drop the rows not yet run (all, or `item`'s): the robot holds where the last one left it."""
        with self._cv:
            if item is None:
                dropped = list(self._queue)
                self._queue.clear()
            else:
                dropped = [q for q in self._queue if q[2] is item]
                self._queue = collections.deque(q for q in self._queue if q[2] is not item)
        for _, _, it in dropped:
            if it.error is None and self.link != "online":
                it.error = self.link_reason
            it.done.set()

    def cancel(self) -> None:
        self._drop_queue()

    def hold_here(self) -> None:
        """Hold the robot where it is now: no queued rows, no actions, the arm at its measured joints, the base at its
        pose now (the base driver brakes to it), the hand as it was last told."""
        self._drop_queue()
        with self.held():
            self.actions.cancel_all(self.time_s, "held")
            self.actions.disengage()
            try:
                p = self.host.proprio()
            except Exception:  # noqa: BLE001  (offline: it holds by itself)
                return
            self.hold, self.hold_mode = [*p["arm_q"], 1.0 if p.get("gripper_closed_cmd") else 0.0], "joints"
            self.actions._hold_base_at(p["base_pose_odom"])

    def proprio(self) -> dict:
        with self.held():
            return self.host.proprio()

    def gripper(self, op: str, *args) -> None:
        with self.held():
            getattr(self.host, op)(*args)

    def wait_step(self, after: int, timeout_s: float = 1.0) -> int:
        """Wait until the world has taken a step after step `after` (at most timeout_s); the step count now."""
        with self._stepped:
            self._stepped.wait_for(lambda: self.steps > after or self._stop.is_set(), timeout=timeout_s)
        return self.steps

    def rgbd(self, names: list[str] | None = None, size: tuple[int, int] | None = None) -> dict:
        """The cameras now (or just `names`; at `size` (width, height): a smaller, cheaper look, K to match)."""

        def grab():
            with self.held() if not self.realtime else _nolock():
                r = hosts.rgbd(self.host, names, size)
            return r

        return self.render(grab)

    def render(self, fn):
        """fn() on the render thread (a simulator's: the one pumping render_jobs), its result."""
        if not self.render_on_main or threading.current_thread() is self._main:
            return fn()
        box: dict = {}
        done = threading.Event()
        self.render_jobs.put((fn, box, done))
        while not done.wait(0.5):
            if self._stop.is_set() and self.render_jobs.empty():
                raise RuntimeError("the world stopped")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def pump(self, timeout_s: float) -> None:
        """Run the render jobs queued (the main thread, while it waits on the episode)."""
        try:
            fn, box, done = self.render_jobs.get(timeout=timeout_s)
        except queue.Empty:
            return
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = e
        done.set()

    def stop(self) -> None:
        self._stop.set()
        self._drop_queue()
        self._thread.join(timeout=5)
        while not self.render_jobs.empty():
            self.pump(0.0)

    def render_video(self) -> list:
        """The episode's frames, from the snapshots (after stop(); on the main thread)."""
        import mujoco

        if not self.snapshots:
            return []
        m, d = self.host.env.model, self.host.env.data
        end = d.qpos.copy()
        frames = []
        for qpos in self.snapshots + [end]:
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            frames.append(self.host.compose_frame())
        self.host.frames = frames[:-1]
        self.host.video_fps = HZ / 3
        return self.host.frames


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def resize(rgbd: dict, size: tuple[int, int]) -> dict:
    """A camera's frame at `size` (width, height) by nearest pixels, K scaled to match."""
    w, h = size
    out = dict(rgbd)
    H, W = rgbd["rgb"].shape[:2]
    ys, xs = (np.arange(h) * H / h).astype(int), (np.arange(w) * W / w).astype(int)
    out["rgb"] = rgbd["rgb"][ys][:, xs]
    if rgbd.get("depth") is not None:
        out["depth"] = rgbd["depth"][ys][:, xs]
    K = np.array(rgbd["K"], dtype=float)
    K[0] *= w / W
    K[1] *= h / H
    out["K"] = K
    return out
