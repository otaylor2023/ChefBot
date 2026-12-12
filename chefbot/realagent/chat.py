"""The person's chat pane for a real-agent run (the lower tmux pane `run` opens; or by hand:
python -m chefbot.realagent chat RUN_DIR). It shows the conversation as it happens and takes a line at a time:

    any text          a message to the agent (it sees it at the top of its next ./robot answer, or is woken by it)
    /pause [why]      stop the running job, hold the agent (no robot commands, no new turn) until /resume
    /resume [what]    carry on; the agent is told what you write and looks before acting
    /stop             stop the running job now (the robot holds); the agent carries on
    /help, /quit
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from chefbot.realagent.server import send_message, send_pause, send_resume, send_stop

HELP = __doc__.split("\n\n", 1)[1].rstrip()


def _show(text: str) -> None:
    sys.stdout.write(f"\r\033[K{text}\n> ")
    sys.stdout.flush()


def _follow(run_dir: Path, stop: threading.Event) -> None:
    """The chat as it happens (talk/chat.log: the server writes both sides), the pause state, the run's end."""
    chat = run_dir / "talk" / "chat.log"
    pause = run_dir / "control" / "pause.json"
    result = run_dir / "result.json"
    pos = 0
    paused = pause.exists()
    ended = result.stat().st_mtime if result.exists() else 0.0
    while not stop.is_set():
        if chat.exists():
            with open(chat) as f:
                f.seek(pos)
                for line in f.read().splitlines():
                    t, _, rest = line.partition(" ")
                    who, _, text = rest.partition(": ")
                    _show(f"{t}  {'you' if who == 'person' else 'AGENT'}: {text}")
                pos = f.tell()
        if pause.exists() != paused:
            paused = pause.exists()
            _show("--- PAUSED: the robot holds, the agent waits (/resume [what you did])" if paused else "--- resumed")
        if result.exists() and result.stat().st_mtime > ended:
            ended = result.stat().st_mtime
            try:
                end = json.loads(result.read_text()).get("end")
            except (OSError, json.JSONDecodeError):
                end = "?"
            _show(f"--- the run ended: {end}  (python -m chefbot.realagent run --resume {run_dir} carries on)")
        time.sleep(0.3)


def chat(run_dir: Path) -> int:
    run_dir = Path(run_dir)
    for _ in range(100):  # the harness may still be making the run's folders
        if (run_dir / "talk" / "inbox").exists():
            break
        time.sleep(0.1)
    else:
        print(f"no run at {run_dir}")
        return 1
    print(f"Talk to the agent running {run_dir.name}.\n{HELP}\n")
    stop = threading.Event()
    threading.Thread(target=_follow, args=(run_dir, stop), daemon=True).start()
    try:
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue
            cmd, _, rest = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                _show(HELP)
            elif cmd == "/pause":
                send_pause(run_dir, rest.strip())
            elif cmd == "/resume":
                try:
                    send_resume(run_dir, rest.strip())
                except SystemExit as e:
                    _show(str(e))
            elif cmd == "/stop":
                send_stop(run_dir)
                _show("--- stopping the running job")
            elif cmd.startswith("/"):
                _show(f"unknown {cmd} (/help)")
            else:
                send_message(run_dir, line)
    except KeyboardInterrupt:
        pass
    stop.set()
    return 0
