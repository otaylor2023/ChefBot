"""The real agent's run log, every line timestamped (local time, to the millisecond, with the date):

  driver.log          the console's lines (short)
  transcript.md       everything in order, in full: each prompt the agent was given, its reasoning, every command it
                      ran with its whole output, its messages, the jobs' starts and ends, reviews and their answers,
                      the person's messages and the agent's replies
  codex_events.jsonl  every Codex event as it came, {"t", "turn", "event"} (or "raw" for a line that isn't JSON)
  robot_calls.jsonl   every ./robot request and the harness's full answer, {"t", "request", "response", "ms"}
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path


def stamp(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t).astimezone().isoformat(timespec="milliseconds")


class RunLog:
    def __init__(self, run_dir: Path, echo: bool = True):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.echo = echo
        self._files = {name: open(self.dir / name, "a") for name in
                       ("driver.log", "transcript.md", "codex_events.jsonl", "robot_calls.jsonl")}  # fmt: skip

    def _write(self, name: str, text: str) -> None:
        f = self._files[name]
        f.write(text)
        f.flush()

    def __call__(self, msg: str) -> None:
        """A console line (and the transcript's)."""
        t = stamp()
        with self.lock:
            if self.echo:
                print(f"{t[11:23]} {msg}", flush=True)
            self._write("driver.log", f"{t} {msg}\n")
            self._write("transcript.md", f"\n`{t}` {msg}\n")

    def entry(self, title: str, body: str = "", lang: str = "") -> None:
        """A transcript entry in full: a heading line, then the body as a block."""
        t = stamp()
        with self.lock:
            text = f"\n### `{t}` {title}\n"
            if body:
                fence = "````" if "```" in body else "```"
                text += f"{fence}{lang}\n{body.rstrip()}\n{fence}\n"
            self._write("transcript.md", text)

    def event(self, turn: int, line: str) -> None:
        try:
            rec = {"t": stamp(), "turn": turn, "event": json.loads(line)}
        except json.JSONDecodeError:
            rec = {"t": stamp(), "turn": turn, "raw": line.rstrip("\n")}
        with self.lock:
            self._write("codex_events.jsonl", json.dumps(rec) + "\n")

    def call(self, request: dict, response: dict, t0: float) -> None:
        rec = {"t": stamp(t0), "request": request, "response": response, "ms": round((time.time() - t0) * 1000)}
        with self.lock:
            self._write("robot_calls.jsonl", json.dumps(rec, default=str) + "\n")

    def close(self) -> None:
        for f in self._files.values():
            f.close()
