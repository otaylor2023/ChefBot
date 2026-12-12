"""A stand-in for runtime/run_real.py in the real agent's tests: no robot. By the skill it is given:
  ask_*    asks for a review (as runtime/review.py writes one) and returns the answer
  slow_*   runs until Ctrl-C (SIGINT), then ends as a stopped episode
  else     returns {ok, skill, args} at once; a program (a folder path) also checks its folder loads as a skill
"""
import argparse
import json
import signal
import sys
import time
import uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--skill")
ap.add_argument("--out", type=Path)
ap.add_argument("--arg", action="append", default=[])
ap.add_argument("--map")
ap.add_argument("--start-at")
ap.add_argument("--no-start-at", action="store_true")
ap.add_argument("--speed")
ap.add_argument("--ready", action="store_true")
ap.add_argument("--keep-arm", action="store_true")
ap.add_argument("--url")
a = ap.parse_args()
args = dict(x.split("=", 1) for x in a.arg)
out = a.out
out.mkdir(parents=True, exist_ok=True)


def finish(end, returned):
    (out / "result.json").write_text(json.dumps({"end": end, "returned": returned}))
    sys.exit(0)


print(f"[run_real] {a.skill} with {args}; out {out}", flush=True)
name = Path(a.skill).name if a.skill.startswith("/") else a.skill
if a.skill.startswith("/"):
    from chefbot import skills

    s = skills.load(a.skill)
    files = sorted(p.name for p in Path(a.skill).iterdir())
    finish("skill returned", {"ok": True, "program": s.manifest["provenance"]["written"], "files": files, "args": args,
                              "arm_only": s.manifest["arm_only"]})
if name.startswith("ask"):
    rid = uuid.uuid4().hex
    folder = out / "reviews" / rid
    folder.mkdir(parents=True)
    (folder / "pole.png").write_bytes(b"png")
    select = "select" in args
    (folder / "request.json").write_text(json.dumps({"request_id": rid, "question": "Is the knob in the hand?",
                                                     "actions": ["point" if select else "retry", "return"],
                                                     "images": ["pole.png"], "image_sizes": {"pole": [64, 48]}}))
    while not (folder / "reply.json").exists():
        time.sleep(0.1)
    reply = json.loads((folder / "reply.json").read_text())
    (folder / "closed").touch()
    if select:
        finish("skill returned", reply)
    finish("skill returned", {"ok": reply["action"] == "retry", "answer": reply["action"]})
if name.startswith("slow"):
    signal.signal(signal.SIGINT, lambda *_: finish("stopped by Ctrl-C", None))
    while True:
        time.sleep(0.1)
finish("skill returned", {"ok": True, "skill": a.skill, "args": args, "start_at": a.start_at, "no_start_at": a.no_start_at})
