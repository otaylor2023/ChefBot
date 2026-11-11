"""The laptop's side of an evidence episode (docs/evidence.md): beginning and ending it on the robot computer, and the
files the robot layer writes into the episode's laptop folder while it is open.

    from chefbot.environments.real import evidence as E
    E.begin(folder, "ep-014", note="pick up the tongs")       # the robot starts recording; folder/episode.json
    ... robot runs (RealHost writes commands.jsonl, events.jsonl, host.jsonl into the folder: CHEFBOT_EVIDENCE_DIR) ...
    E.end(folder, reason="ok")                                # the robot stops; it finishes its files in the background
    chefbot.onboard.evidence.fetch("ep-014", "~/chefbot_evidence", folder)   # then copy them here

begin / end / status go over the onboard server's side channel (interface/transport/onboard.py EVIDENCE_PATH), which
works beside a run's own connection; RealEnv.episode_begin / episode_end do the same over a run's connection.

Laptop files (one JSON object per line, t in seconds since begin on this computer's clock: episode.json's wall_t0):
    episode.json      id, note, wall_t0, robot (the robot's reply to begin), end {wall, reason, robot}
    commands.jsonl    every command the robot layer accepted, as sent: t, run, op (act|act_arm|act_joints|act_base|
                      gripper_move|gripper_grasp|hold), payload, result (ok | halted: reason)
    events.jsonl      t, kind (run_start|run_end|halt|safety_stop|link_drop|link_back), run, detail
    host.jsonl        each control step (15 Hz): t, run, step, mode, target, flange_pose_odom, base_pose_odom,
                      arm_q_cmd, layer_gripper_command, odom_in_driver (the run's odom origin in the driver's odometry)
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from chefbot.interface.transport import onboard as P

EPISODE_FILE = "episode.json"
ENV_DIR = "CHEFBOT_EVIDENCE_DIR"  # the open episode's laptop folder, for the robot runs a harness starts
ENV_RUN = "CHEFBOT_RUN_ID"  # the run's id in the evidence (default: its output folder's name)
ROW_OPS = {"whole": "act", "arm": "act_arm", "joints": "act_joints", "base": "act_base"}


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _r(v, n: int = 5):
    if v is None:
        return None
    a = np.asarray(v, dtype=float)
    return np.round(a, n).tolist()


class EvidenceLog:
    """The open episode's laptop files, appended to by every robot run in it (each its own process). Thread-safe."""

    def __init__(self, folder, run: str | None = None):
        self.dir = Path(folder)
        info = json.loads((self.dir / EPISODE_FILE).read_text()) if (self.dir / EPISODE_FILE).exists() else {}
        self.id = info.get("id")
        self.wall0 = float(info.get("wall_t0") or time.time())
        self.run = run
        self._lock = threading.Lock()
        self._files: dict[str, object] = {}
        self._last_row = None

    @classmethod
    def open(cls, folder=None, run: str | None = None, log=print) -> "EvidenceLog | None":
        """The log for `folder` (default $CHEFBOT_EVIDENCE_DIR), or None: no folder, or its episode has ended."""
        folder = folder or os.environ.get(ENV_DIR)
        if not folder:
            return None
        f = Path(folder) / EPISODE_FILE
        if f.exists() and json.loads(f.read_text()).get("end"):
            log(f"[evidence] the episode in {folder} has ended: this run is not recorded in it")
            return None
        Path(folder).mkdir(parents=True, exist_ok=True)
        return cls(folder, run or os.environ.get(ENV_RUN))

    def t(self) -> float:
        return round(time.time() - self.wall0, 4)

    def _write(self, name: str, row: dict) -> None:
        line = json.dumps(row, default=_jsonable) + "\n"
        with self._lock:
            f = self._files.get(name)
            if f is None:
                f = self._files[name] = open(self.dir / name, "a", buffering=1)
            f.write(line)

    def command(self, op: str, payload, result: str = "ok") -> None:
        self._write("commands.jsonl", {"t": self.t(), "run": self.run, "op": op, "payload": payload, "result": result})

    def row_command(self, row, mode: str, result: str) -> None:
        """A control row the layer accepted; the same row again (a hold re-applied) is not repeated."""
        key = (tuple(round(float(v), 6) for v in row), mode)
        if key == self._last_row and result == "ok":
            return
        self._last_row = key if result == "ok" else None
        self.command(ROW_OPS.get(mode, mode), {"row": [round(float(v), 6) for v in row], "mode": mode}, result)

    def event(self, kind: str, **detail) -> None:
        self._write("events.jsonl", {"t": self.t(), "kind": kind, "run": self.run, "detail": detail})

    def host_row(self, row: dict) -> None:
        self._write("host.jsonl", {"t": self.t(), "run": self.run, **row})

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files = {}


# -- beginning and ending on the robot ---------------------------------------------------------------------------


class EvidenceChannel:
    """The onboard server's side channel: episode ops only, beside any run's connection."""

    def __init__(self, url: str, timeout_s: float = 10.0):
        from websockets.sync.client import connect

        from chefbot.interface.transport.protocol import unpack

        self.timeout_s = timeout_s
        self._conn = connect(url.rstrip("/") + P.EVIDENCE_PATH, max_size=None, open_timeout=timeout_s).__enter__()
        hello = unpack(self._conn.recv(timeout=timeout_s))
        if hello.get("type") != P.HELLO or not hello.get("evidence"):
            self._conn.close()
            raise RuntimeError(f"the onboard server doesn't record evidence (an older server?): {hello}")
        self._ids = itertools.count()

    def request(self, op: str, **fields) -> dict:
        from chefbot.interface.transport.protocol import pack, unpack

        rid = next(self._ids)
        self._conn.send(pack({"op": op, "id": rid, **fields}))
        if op == P.EPISODE_MOUNTS:
            return {}
        while True:
            reply = unpack(self._conn.recv(timeout=self.timeout_s))
            if reply.get("id") == rid:
                return reply

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def robot_meta(note: str = "", robot: str = "tidybot_fr3", config=None) -> dict:
    """What the robot side needs to place its frames as RealEnv does: the cameras' mounts (environments/real
    config.yaml) and the arm's mount on the base (the embodiment's)."""
    from chefbot.environments.real.env import CONFIG, load_config

    c = load_config(config or CONFIG)
    mounts = {n: {"parent": m["parent"], "T": np.asarray(m["T"], dtype=float).tolist()} for n, m in (c.get("cameras") or {}).items()}
    try:
        from chefbot import embodiments
        from chefbot.interface.types import Pose2D

        arm_mount = np.asarray(embodiments.load(robot).kin.root_in_world(Pose2D(0.0, 0.0, 0.0)), dtype=float).tolist()
    except Exception:  # noqa: BLE001  (no robot software here: the wrist camera's pose is left to the laptop)
        arm_mount = None
    return {"note": note, "mounts": mounts, "arm_mount": arm_mount}


def _url(url: str | None) -> str:
    if url:
        return url
    from chefbot.environments.real.env import load_config

    return load_config()["url"]


def begin(folder, episode_id: str, note: str = "", url: str | None = None, env=None, meta: dict | None = None,
          timeout_s: float = 10.0) -> dict:  # fmt: skip
    """Begin `episode_id` on the robot (over `env`, a RealEnv, or the side channel at `url`) and write its laptop
    folder's episode.json. Returns the robot's status. An episode open on the robot is ended first ("superseded")."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    wall0 = time.time()
    info = {"id": episode_id, "note": note, "wall_t0": round(wall0, 4)}
    (folder / EPISODE_FILE).write_text(json.dumps(info, indent=1))
    if env is not None:
        st = env.episode_begin(episode_id, note=note, meta=meta, timeout_s=timeout_s)
    else:
        m = {**robot_meta(note), **(meta or {}), "laptop_wall_t0": round(wall0, 4)}
        with EvidenceChannel(_url(url), timeout_s) as ch:
            reply = ch.request(P.EPISODE_BEGIN, episode=episode_id, meta=m)
        if not reply.get("ok"):
            raise RuntimeError(f"the robot refused episode {episode_id}: {reply.get('error')}")
        st = reply["episode"]
    info["robot"] = st
    (folder / EPISODE_FILE).write_text(json.dumps(info, indent=1, default=_jsonable))
    return st


def end(folder, reason: str = "ended", url: str | None = None, env=None, timeout_s: float = 10.0) -> dict:
    """End the folder's episode on the robot (it finishes its files in the background) and mark episode.json ended."""
    folder = Path(folder)
    info = json.loads((folder / EPISODE_FILE).read_text())
    if env is not None:
        st = env.episode_end(info["id"], reason=reason, timeout_s=timeout_s)
    else:
        with EvidenceChannel(_url(url), timeout_s) as ch:
            reply = ch.request(P.EPISODE_END, episode=info["id"], reason=reason)
        if not reply.get("ok"):
            raise RuntimeError(f"ending episode {info['id']} on the robot: {reply.get('error')}")
        st = reply["episode"]
    info["end"] = {"wall": round(time.time(), 4), "t": round(time.time() - float(info["wall_t0"]), 4), "reason": reason, "robot": st}
    (folder / EPISODE_FILE).write_text(json.dumps(info, indent=1, default=_jsonable))
    return st


def status(url: str | None = None, timeout_s: float = 10.0) -> dict:
    """The robot's recorder: the open (or last) episode and its counts."""
    with EvidenceChannel(_url(url), timeout_s) as ch:
        reply = ch.request(P.EPISODE_STATUS)
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error"))
    return reply["episode"]
