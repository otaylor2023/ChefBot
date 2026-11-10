"""The FR3 episode hosts an agent runs on, from a spec, and what the runtime needs of them beyond chefbot-v1's host
(the link: is the robot there, has it come back).

    host, task = make("sim:worlds/s3", robot, speed, out, sim="real_odometry")    the MuJoCo trainsim: a world folder
                                                                                (world.xml + annotations.yaml), run by
                                                                                agentic-skills-exploration's sim/ (on
                                                                                the PYTHONPATH; imported only here)
    host, task = make("real:ws://127.0.0.1:8765", robot, speed, out, base="odometry")
                                                                                the real robot (or whatever stands
                                                                                behind its onboard server): RealHost (task None)
    host, task = make("real", ...)                                              the real robot at its config's URL

Both run ChefBot's robot layer underneath (chefbot/host RobotLayer): the controller, caps, keep-out, SafetyStop, hold.

The link. A real host reports a dropped link as a fault of its robot layer (no state from the onboard server, the
control loop stalled, the arm driver not publishing): link_lost says which faults are that, rather than a refused
command (SafetyStop, a base stop: the robot halted until reset). link_back asks the host whether it answers again, and
resume() restarts control where the robot is, odom unchanged. A restart of the robot's software looks the same: the
robot dropping out and coming back.
"""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path

OFFLINE_WORDS = ("no state from the robot", "control loop stalled", "isn't publishing", "lost the onboard server", "connection",
                 "websocket", "timed out", "broken pipe")  # fmt: skip
STATE_FRESH_S = 0.4  # a state this fresh: the robot answers again (RealHost's STATE_LATE_S)
ARM_LIVE_S = 0.5  # the arm's joints changed within this: its driver publishes (the robot layer's ARM_FROZEN_S)


def make(spec: str, robot, speed, out: Path, sim: str | dict | None = "real", robot_dir: Path | None = None, record: bool = False,
         base: str = "hold", ready: bool = False, log=print):  # fmt: skip
    """(host, task) for `spec`: "sim:WORLD_DIR" or "real[:URL]". The host is started (the task's start in a sim)."""
    kind, _, arg = spec.partition(":")
    if kind == "sim":
        from sim import options as O  # agentic-skills-exploration's simulator: a trainsim only
        from sim.world import world_host, world_task

        host = world_host(Path(arg), robot, speed, Path(out), record=record, sim_options=O.resolve(sim), robot_dir=robot_dir)
        return host, world_task(host)
    if kind == "real":
        from chefbot.environments.real.host import RealHost

        host = RealHost(robot, speed, Path(out), confirm=False, base=base, url=arg or None, log=log)
        if ready:
            host.go_ready(confirm=False)
        return host, None
    raise ValueError(f"a host is sim:WORLD_DIR or real[:URL], not {spec!r}")


def fault_text(e: BaseException) -> str:
    s = str(e)
    return s[len("robot halted: "):] if s.startswith("robot halted: ") else s


def _fault_of(host, e: BaseException) -> BaseException:
    layer = getattr(host, "layer", None)
    return getattr(layer, "fault", None) or getattr(host, "fault", None) or e


def link_lost(host, e: BaseException) -> bool:
    """Is this fault the robot dropping off (not a command the robot layer refused)?"""
    f = _fault_of(host, e)
    if isinstance(f, (ConnectionError, TimeoutError, BrokenPipeError)):
        return True
    text = f"{fault_text(e)} {f}".lower()
    return any(w in text for w in OFFLINE_WORDS)


def link_back(host) -> bool:
    """Does the robot answer again (a fresh state, the arm's driver publishing)? A host with no link to lose (a
    stepped simulator) or that says nothing about it never comes back by itself."""
    if hasattr(host, "link_ok"):
        return bool(host.link_ok())
    env = getattr(host, "raw_env", None)
    age = getattr(env, "state_age", None)
    if age is None:
        return False
    try:
        if age() > STATE_FRESH_S:
            return False
        frozen = getattr(env, "arm_frozen_s", None)
        if frozen is None and hasattr(env, "raw_state"):
            frozen = lambda: (env.raw_state() or {}).get("arm_frozen_s")  # noqa: E731
        f = frozen() if frozen is not None else None
        return f is None or f < ARM_LIVE_S
    except Exception:  # noqa: BLE001
        return False


def resume(host) -> None:
    """Control again, where the robot is now (odom unchanged: the episode's frames stay): the robot layer's fault
    cleared, a real host's control thread restarted holding where the arm is."""
    if hasattr(host, "resume"):
        host.resume()
        return
    layer = getattr(host, "layer", None)
    if hasattr(host, "_control") and layer is not None:  # RealHost: its control thread ended with the fault
        host._stop = True
        if host._thread is not None and host._thread is not threading.current_thread():
            host._thread.join(timeout=2.0)
        layer.fault, host.fault = None, None
        host.ctl._t_next = float(host.raw_env.get_state().time)  # the step clock from now (no burst of missed steps)
        host._row, host._hold, host._stop = None, layer.hold_row(), False
        n = host.step_count
        host._thread = threading.Thread(target=host._control, name="real-host-control", daemon=True)
        host._thread.start()
        t_end = time.monotonic() + 2.0
        while host.fault is None and host.step_count <= n and time.monotonic() < t_end:
            time.sleep(0.01)
        return
    if layer is not None:
        layer.fault = None
        return
    raise RuntimeError(f"{type(host).__name__} can't resume")


def rgbd(host, names, size) -> dict:
    """host.rgbd(names[, size]): `size` where the host renders small itself (a simulator), else resized here."""
    if size is None:
        return host.rgbd(names)
    try:
        takes = "size" in inspect.signature(host.rgbd).parameters
    except (TypeError, ValueError):
        takes = False
    if takes:
        return host.rgbd(names, tuple(size))
    from .world import resize

    return {n: resize(c, tuple(size)) for n, c in host.rgbd(names).items()}
