"""A local page to type a dish, start the run, and watch its whole trajectory being built: the recipe stages, the job,
the planner's conversation, then each turn of the agent loop, next to the ground-truth kitchen and the robot's belief
map. Past runs open in the same page (and replay step by step). A second page, /code, shows the repo's source.

    python -m chefbot.scripts.run_live                                  # http://127.0.0.1:8790
    python -m chefbot.scripts.run_live --runs ../../ChefBot/runs        # also list the runs of another checkout

Run on the page starts chefbot/scripts/cook.py (paid LLM calls, capped by its --max-cost); the page asks first.
The OpenRouter key is read from .env (this checkout's, else --dotenv) into the cook process only: never served.

Every step is built from the files the run writes, with the same code as the Harbor export (to_harbor.py) and the
run page (run_view.py): recipe_planning/runs/find/<run>/ (the recipe stages), chefbot/jobs/web_<dish>.yaml (the job),
runs/<run>/ (planner.json, run.jsonl with the turn and belief records, requests/, end.json, video.mp4).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from chefbot.scripts import book

REPO = Path(__file__).resolve().parents[2]
HIDDEN = re.compile(r"(^|/)(\.env[^/]*|.*\.pem|.*secret.*|.*credential.*|.*token.*\.json)$", re.I)

PREP = {"request": "recipe", "recipe search": "recipe", "find.py": "recipe", "translate": "recipe", "extract": "recipe",
        "recipe ir checker": "recipe", "kitchen map": "job", "web_job.py": "job", "planner": "plan", "executor": "exec",
        "end": "after"}
SOURCE = {"recipe search": "recipe_planning/find_recipe.py", "find.py": "recipe_planning/find_recipe.py",
          "translate": "recipe_planning/find_recipe.py", "extract": "recipe_planning/find_recipe.py",
          "recipe ir checker": "recipe_planning/find_recipe.py", "kitchen map": "chefbot/scripts/web_job.py",
          "web_job.py": "chefbot/scripts/web_job.py", "planner": "chefbot/agent/plan/planner.py",
          "executor": "chefbot/agent/harnesses/plan_loop/runner.py", "turn": "chefbot/agent/harnesses/plan_loop/runner.py",
          "end": "chefbot/agent/memory/reflect.py"}


def _load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _short(model: str | None) -> str:
    return (model or "").split("/")[-1]


def _first(text) -> str:
    return next((x.strip() for x in str(text or "").splitlines() if x.strip()), "")


def _txt(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return json.dumps(content, ensure_ascii=False) if content is not None else ""


def _call_text(c: dict) -> str:
    args = c.get("arguments") or {}
    if isinstance(args, str):
        args = _try_json(args)
    inner = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items()) if isinstance(args, dict) else str(args)
    return f"{c.get('function_name')}({inner})"


def _try_json(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return s


# -- the kitchen: fixtures, truth and belief per turn ------------------------------------------------------------------


def fixtures_for(start: dict) -> dict[str, list[float]]:
    cands = []
    if start.get("map_dir"):
        cands.append(Path(start["map_dir"]))
    lay, sty = start.get("layout"), start.get("style")
    if lay is not None:
        cands.append(REPO / "maps" / f"robocasa_layout{int(lay):03d}_style{int(sty or lay):03d}")
    for d in cands:
        f = d / "semantic_map.yaml"
        if f.exists():
            try:
                raw = yaml.safe_load(f.read_text()) or {}
            except yaml.YAMLError:
                continue
            return {k: list(v["location"])[:2] for k, v in (raw.get("fixtures") or {}).items() if v.get("location")}
    return {}


LINE = re.compile(r"^([\w\- ]+): (on|in|inside) (\S+)\s*$")


def truth_places(world: list[str]) -> dict[str, str]:
    out = {}
    for line in world or []:
        line = line.lstrip("+- ").strip()
        m = LINE.match(line)
        if m:
            out[m.group(1)] = m.group(3)
        elif re.match(r"^[\w\- ]+: held\s*$", line):
            out[line.split(":")[0]] = "gripper"
        elif re.match(r"^[\w\- ]+: on the floor\s*$", line):
            out[line.split(":")[0]] = "floor"
    return out


def place_xy(name: str, places: dict, fx: dict, robot, seen=None) -> list[float] | None:
    seen = seen or set()
    at = places.get(name)
    if at == "gripper":
        return robot[:2] if robot else None
    if at in fx:
        return fx[at]
    if at in places and at not in seen:
        return place_xy(at, places, fx, robot, seen | {name})
    base = re.sub(r"_\d+$", "", at or "")
    return fx.get(base)


# -- the trajectory ------------------------------------------------------------------------------------------------------


def origin_lite(find: Path | None, job: Path | None, typed: str | None) -> dict | None:
    """What run_view.origin gives, before the run folder exists (the cook is still finding the recipe or mapping it)."""
    from chefbot.scripts.run_view import _load as rv_load
    from chefbot.scripts.trace_view import find_stages

    stages = find_stages(find) if find and find.exists() else []
    for s in stages:
        if s["id"] == "extract_check":
            r = rv_load(next(iter(sorted(find.glob("steps__*/result.json"))), Path("-")), {}) or {}
            s["recipe_steps"] = [{"id": x.get("id"), "verb": x.get("verb"), "quote": (x.get("evidence") or {}).get("quote"),
                                  "prov": (x.get("evidence") or {}).get("prov")} for x in (r.get("recipe") or {}).get("steps", [])]
    jd = None
    if job and job.exists():
        try:
            j = yaml.safe_load(job.read_text()) or {}
            sec = j.get("robocasa") or j.get("symbolic") or {}
            jd = {"file": str(job.relative_to(REPO)) if job.is_relative_to(REPO) else str(job), "prompt": j.get("prompt"), "objects": sec.get("objects"),
                  "success": sec.get("success")}
        except (yaml.YAMLError, ValueError):
            jd = None
    return {"typed": typed, "stages": stages, "job": jd}


def _context(run: Path, turn: int, records: dict) -> dict | None:
    r = records.get(turn)
    if r and r.get("context"):
        c = r["context"]
        return {"system": c.get("system_chars"), "window": c.get("window_chars"), "state": c.get("task_state_chars"),
                "window_turns": c.get("window_turns"), "window_n": c.get("window_n"), "dropped": c.get("dropped_turns")}
    f = run / "requests" / f"{turn:04d}.json"
    q = _load(f, None)
    if not q:
        return None
    msgs = q.get("messages") or []
    if not msgs:
        return None
    win = msgs[1:-1]
    return {"system": len(_txt(msgs[0].get("content"))), "window": sum(len(_txt(m.get("content"))) for m in win),
            "state": len(_txt(msgs[-1].get("content"))), "window_turns": sum(1 for m in win if m.get("role") == "assistant"),
            "window_n": None, "dropped": None}


def _obs_cells(text: str) -> list[dict]:
    cells = []
    for i, part in enumerate(re.split(r"\n\n(?=done_when check|plan:|event:|kitchen after|believes|BELIEF|map )", text)):
        p = part.strip()
        if not p:
            continue
        if p.startswith("done_when check"):
            judge = "LLM judge" in p.split("\n")[0]
            cells.append({"role": "judge" if judge else "code", "head": "observation: done_when check", "body": p,
                          "bad": False})
        elif p.startswith("plan:") or p.startswith("event:"):
            cells.append({"role": "harness", "head": "observation: " + p.split(":")[0], "body": p})
        elif p.startswith("kitchen after"):
            cells.append({"role": "kitchen", "head": "observation: true kitchen (never shown to the agent)", "body": p,
                          "fold": True})
        elif i == 0:
            cells.append({"role": "kitchen", "head": "observation: result", "body": p, "bad": p.startswith("FAILED")})
        else:
            cells.append({"role": "harness", "head": "observation", "body": p})
    return cells


def build(run: Path | None = None, find: Path | None = None, job: Path | None = None, typed: str | None = None) -> dict:
    from chefbot.scripts import to_harbor as H
    from chefbot.scripts.run_view import load_run

    d, start, end, events = {}, {}, {}, []
    if run and (run / "start.json").exists():
        d = load_run(run)
        start, end = _load(run / "start.json", {}), _load(run / "end.json", {}) or {}
        events = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines() if x.strip().endswith("}")] \
            if (run / "run.jsonl").exists() else []
        origin = d.get("origin") or origin_lite(find, job, typed)
        if typed and origin and not origin.get("typed"):
            origin["typed"] = typed
    else:
        origin = origin_lite(find, job, typed)

    S = H.Steps(datetime.now())
    H.preparation(S, origin)
    model = (d.get("models") or {}).get("agent")
    if d:
        t0 = next((t for t in d["turns"] if t["turn"] == 0), None)
        for c in (t0 or {}).get("planning") or []:
            if not c.get("turn"):
                H.planner_call(S, c, model, first=True)
        H._number_plan(S, 0)
        H.executor(S, d, datetime.now(), {}, model, None)
        if d.get("summary"):
            S.add("agent", d["summary"], model_name=model, extra={"stage": "end", "outcome": d.get("outcome")})

    turn_recs = {e.get("turn"): e for e in events if e.get("kind") == "turn"}
    beliefs = {}
    for e in events:
        if e.get("kind") == "belief":
            beliefs[e.get("turn") or 0] = e
    fx = fixtures_for(start) if start else {}
    steps, maps, last_turn = [], {}, None
    poses = {t["turn"]: t.get("pose") for t in d.get("turns") or []} if d else {}
    worlds = {t["turn"]: t.get("world") for t in d.get("turns") or []} if d else {}

    def map_at(n: int) -> dict:
        if n in maps:
            return maps[n]
        world = worlds.get(n) or (start.get("world") if n == 0 else None) or []
        pose = poses.get(n)
        robot = [pose["x"], pose["y"], pose.get("yaw", 0)] if isinstance(pose, dict) and "x" in pose else \
            (list(pose)[:3] if isinstance(pose, (list, tuple)) else None)
        places = truth_places(world)
        truth = [{"name": k, "at": v, "xy": place_xy(k, places, fx, robot)} for k, v in places.items()]
        b = beliefs.get(n) or beliefs.get(max([k for k in beliefs if k <= n], default=-1))
        belief = [{"name": o["name"], "at": o.get("in") or ("gripper" if b.get("held") == o["name"] else "?"),
                   "band": o.get("band"), "xy": o.get("xy") or fx.get(o.get("in") or "")} for o in (b or {}).get("objects") or []]
        if b and b.get("held") and all(o["name"] != b["held"] for o in belief):
            belief.append({"name": b["held"], "at": "gripper", "band": "sure", "xy": robot[:2] if robot else None})
        maps[n] = {"truth": truth, "belief": belief, "robot": robot}
        return maps[n]

    pending_user = None
    for s in S.steps:
        x = s.get("extra") or {}
        stage = x.get("stage") or ("turn" if x.get("turn") is not None else "")
        section = "exec" if x.get("turn") is not None else PREP.get(stage, "recipe")
        src = s["source"]
        role = "user" if src == "user" else "system" if src == "system" else "code" if x.get("code") else \
            "planner" if stage == "planner" else "agent" if (x.get("turn") is not None or stage == "end") else "recipe"
        msg = s.get("message") or ""
        name = re.match(r"^\[([^\]]+)\]\s*", msg)
        if name:
            msg = msg[name.end():]
        m = s.get("metrics") or {}
        meta = " · ".join(p for p in [
            _short(s.get("model_name")),
            f"{m['prompt_tokens']:,} in / {m.get('completion_tokens') or 0:,} out" if m.get("prompt_tokens") else "",
            f"cached {m['cached_tokens']:,}" if m.get("cached_tokens") else "",
            f"${m['cost_usd']:.4f}" if m.get("cost_usd") else "",
            f"sim {x['sim_s']:.0f} s" if x.get("sim_s") is not None else "",
            f"{x['latency_s']:.1f} s" if x.get("latency_s") else ""] if p)
        cells, extra_steps = [], []
        if src in ("user", "system"):
            title = ("System prompt: " if src == "system" else "Message to ") + {"request": "the request", "planner": "the planner",
                                                                                 "executor": "the agent (executor)"}.get(stage, stage or "the run")
            if stage == "request":
                title = "Request typed"
            cells.append({"role": role, "head": "system prompt" if src == "system" else "message", "body": msg,
                          "fold": src == "system"})
        elif x.get("turn") is not None:
            n = x["turn"]
            title = f"Turn {n}" + (f" · step {x['active_step']}" if x.get("active_step") else "")
            ctx = _context(run, n, turn_recs) if run else None
            if ctx:
                cells.append({"role": "harness", "head": "sent to the agent: context", "ctx": ctx,
                              "body": f"system prompt {ctx['system']:,} chars (cached) + recent calls {ctx['window']:,}"
                                      f" ({ctx['window_turns']} turns{', window ' + str(ctx['window_n']) if ctx.get('window_n') else ''})"
                                      f" + TASK STATE {ctx['state']:,}"
                                      + (f"\n{ctx['dropped']} earlier turns dropped out of the window" if ctx.get("dropped") else "")})
            if x.get("task_state"):
                cells.append({"role": "harness", "head": "sent to the agent: TASK STATE", "body": x["task_state"]})
            cells.append({"role": "agent", "head": "message", "body": msg or "(no words, only the call)"})
            for c in s.get("tool_calls") or []:
                cells.append({"role": "agent", "head": "tool call", "body": _call_text(c)})
            for r in (s.get("observation") or {}).get("results") or []:
                cells += _obs_cells(_txt(r.get("content")))
            last_turn = n
        else:
            title = name.group(1) if name else (stage or "step")
            if stage == "planner":
                title = "planner"
            if stage == "end":
                title = "The agent finishes"
            if msg.strip():
                cells.append({"role": role, "head": "message", "body": msg})
            calls = s.get("tool_calls") or []
            res = {r.get("source_call_id"): _txt(r.get("content")) for r in (s.get("observation") or {}).get("results") or []}
            for c in calls:
                body = res.get(c.get("tool_call_id"), "")
                if c.get("function_name") == "ask_user":
                    title = "asks the user"
                    cells.append({"role": role, "head": "tool call", "body": _call_text(c)})
                    ans = re.sub(r"^The user answers:\s*", "", body)
                    nobody = ans.startswith("Nobody can answer")
                    extra_steps.append({"role": "nobody" if nobody else "user", "title": "no one answers (default reply)" if nobody
                                        else "the user answers", "meta": "", "cells": [{"role": "nobody" if nobody else "user",
                                                                                        "head": "message back to the planner", "body": ans}]})
                    continue
                if stage == "planner":
                    if c.get("function_name") == "submit_plan":
                        title = "submits a plan"
                    cells.append({"role": role, "head": "tool call", "body": _call_text(c), "fold": len(_call_text(c)) > 400})
                    if body:
                        ok = body.strip().startswith("Accepted")
                        cells.append({"role": "code", "head": "observation: " + ("plan accepted" if ok else "reply"), "body": body,
                                      "bad": c.get("function_name") == "submit_plan" and not ok})
                else:
                    cells.append({"role": role, "head": "tool call" if role == "code" else "called as",
                                  "body": _call_text(c)})
                    if body:
                        cells.append({"role": role, "head": "result" if role == "code" else "reply (after the code checks)",
                                      "body": body})
            for rej in x.get("rejected_plans") or []:
                cells.append({"role": "code", "head": "observation: plan rejected", "body": "\n".join(rej) if isinstance(rej, list) else str(rej), "bad": True})
        bad = any(c.get("bad") for c in cells)
        call = next((c["body"] for c in cells if c["head"] in ("tool call", "called as")), "")
        res = next((c["body"] for c in cells if c["head"].startswith("observation: result") or c["head"] in ("result", "reply (after the code checks)", "observation: reply", "observation: plan accepted")), "")
        summary = (call + "   →   " + _first(res)) if call and res else (call or _first(cells[-1]["body"] if cells else ""))
        steps.append({"section": section, "role": role, "title": title, "meta": meta, "cells": cells, "summary": summary,
                      "bad": bad, "turn": last_turn, "video_s": x.get("video_s"), "src": SOURCE.get(stage)})
        for e in extra_steps:
            steps.append({"section": section, **e, "summary": _first(e["cells"][0]["body"]), "bad": False, "turn": last_turn,
                          "src": "chefbot/agent/plan/planner.py"})

    # after the run: the verifier, the reflection, memory in and out
    if end:
        gt = end.get("ground_truth") or {}
        steps.append({"section": "after", "role": "code", "title": "Verifier: the job's success check on the true kitchen",
                      "meta": "chefbot/environments/success.py", "turn": last_turn, "src": "chefbot/environments/success.py",
                      "cells": [{"role": "code", "head": "result", "body": f"{'SUCCESS' if gt.get('success') else 'FAILED'}\n"
                                 f"missing: {gt.get('missing')}\nforbidden present: {gt.get('forbidden_present')}",
                                 "bad": not gt.get("success")},
                                {"role": "kitchen", "head": "final kitchen", "body": "\n".join(end.get("world") or []), "fold": True}],
                      "summary": f"{'SUCCESS' if gt.get('success') else 'FAILED'} · outcome {end.get('outcome')}",
                      "bad": not gt.get("success")})
        refl = next((e for e in events if e.get("kind") == "reflection"), None)
        if refl:
            notes = refl.get("notes") or []
            steps.append({"section": "after", "role": "agent", "title": "Reflection: the agent writes lessons for future runs",
                          "meta": f"${refl['cost_usd']:.4f}" if refl.get("cost_usd") else "", "turn": last_turn,
                          "src": "chefbot/agent/memory/reflect.py",
                          "cells": [{"role": "agent", "head": "note_lesson", "body": n} for n in notes] or
                                   [{"role": "agent", "head": "reply", "body": "(no new lesson)"}],
                          "summary": f"{len(notes)} lesson(s): " + (_first(notes[0]) if notes else "none"), "bad": False})
        mem = [(f, run / f) for f in ("memory_in.yaml", "memory_out.yaml", "lessons_in.json", "lessons_out.json") if (run / f).exists()]
        if mem:
            steps.append({"section": "after", "role": "code", "title": "Memory in and out", "meta": "files in the run folder",
                          "turn": last_turn, "cells": [{"role": "code", "head": f, "body": p.read_text()[:6000], "fold": True} for f, p in mem],
                          "summary": ", ".join(f for f, _ in mem), "bad": False})

    for i, st in enumerate(steps):
        st["key"] = f"{st['section']}:{i}:{st['title']}"
        st["num"] = i + 1
    used = sorted({st["turn"] for st in steps if st["turn"] is not None} | ({0} if d else set()))
    for n in used:
        map_at(n)
    tt = end.get("totals") or {}
    cost = sum(float((s.get("metrics") or {}).get("cost_usd") or 0) for s in S.steps)
    return {"steps": steps, "fixtures": fx, "maps": maps, "start_turn": 0 if d else None,
            "run": str(run) if run else None, "video": str(run / "video.mp4") if run and (run / "video.mp4").exists() else None,
            "header": {"task": start.get("task") or (job.stem if job else None), "env": start.get("env"), "seed": start.get("seed"),
                       "model": model, "outcome": end.get("outcome"), "success": (end.get("ground_truth") or {}).get("success"),
                       "turns": tt.get("turns"), "errors": tt.get("errors"), "cost": round(cost, 4), "sim_s": tt.get("sim_s"),
                       "typed": (origin or {}).get("typed")}}


# -- runs on disk, and cook processes ------------------------------------------------------------------------------------


class Server:
    def __init__(self, roots: list[Path], dotenv: Path | None, python: str):
        # Every root is kept even if it does not exist yet (a fresh checkout's runs/ appears with its first cook) and
        # each is listed once (--runs runs is this checkout's runs/ again).
        self.roots = list(dict.fromkeys(r.resolve() for r in roots))
        self.dotenv, self.python = dotenv, python
        self.jobs: dict[str, dict] = {}
        self.cache: dict[str, tuple[float, dict]] = {}
        self.lock = threading.Lock()

    def kitchen(self) -> dict:
        """What the front's kitchen pill says, checked rather than assumed: can the python that runs cook.py import
        robosuite and robocasa, and is there a model key. Checked once (an import of robocasa takes a few seconds)."""
        if getattr(self, "_kitchen", None) is None:
            p = subprocess.run([self.python, "-c", "import robosuite, robocasa"], capture_output=True, text=True,
                               env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "")})
            ok, key = p.returncode == 0, bool(self.dotenv) or bool(os.environ.get("OPENROUTER_API_KEY"))
            err = (p.stderr.strip().splitlines() or [""])[-1][:200]
            self._kitchen = {"robocasa": ok, "key": key, "ready": ok and key,
                             "text": ("RoboCasa kitchen, ready" if ok and key else "RoboCasa ready, no model key" if ok
                                      else "RoboCasa not installed here"),
                             "detail": "" if ok else err}
        return self._kitchen

    def allowed(self, p: Path) -> bool:
        p = p.resolve()
        return any(p.is_relative_to(r) for r in self.roots + [REPO])

    def runs(self) -> list[dict]:
        out, seen = [], set()
        for root in self.roots:
            if not root.exists():
                continue
            for s in root.glob("**/start.json"):
                run = s.parent.resolve()
                if run in seen:  # one root inside another
                    continue
                seen.add(run)
                if "harbor" in run.parts or "cook" in run.parts:
                    continue
                e = _load(run / "end.json", {}) or {}
                st = _load(s, {}) or {}
                out.append({"path": str(run), "name": run.name, "root": str(root), "task": st.get("task"), "env": st.get("env"),
                            "success": (e.get("ground_truth") or {}).get("success"), "done": bool(e), "mtime": s.stat().st_mtime,
                            "video": (run / "video.mp4").exists()})
        return sorted(out, key=lambda r: -r["mtime"])[:300]

    def state(self, run: Path) -> dict:
        key = str(run)
        sig = max([p.stat().st_mtime for p in (run / "run.jsonl", run / "end.json", run / "planner.json", run / "start.json") if p.exists()]
                  or [0])
        with self.lock:
            hit = self.cache.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        data = build(run)
        data["story"] = self.story(run, None, None, None)
        with self.lock:
            self.cache[key] = (sig, data)
        return data

    def story(self, run: Path | None, job: Path | None, find: Path | None, typed: str | None) -> dict | None:
        from chefbot.scripts.run_story import build_story, find_dir_for

        try:
            return build_story(run, job, find or find_dir_for(run, self.roots + [REPO / "runs"]), typed)
        except Exception as exc:  # the story is a view: a run it can't tell still opens in Details
            return {"error": f"{type(exc).__name__}: {exc}"}

    def start_cook(self, dish: str, env: str, seed: int, max_cost: float, video: bool, lib: str = "chefbot",
                   find_only: bool = False, job: str | None = None) -> str:
        child = dict(os.environ, PYTHONPATH=str(REPO))
        if self.dotenv and self.dotenv.exists():
            for line in self.dotenv.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    child.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))
        slug = re.sub(r"[^a-z0-9]+", "_", dish.lower()).strip("_")
        jid = time.strftime("%Y%m%d_%H%M%S") + "_" + slug
        log = REPO / "runs" / "live" / f"{jid}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.python, "-u", "-m", "chefbot.scripts.cook", dish, "--env", env, "--seed", str(seed), "--max-cost", str(max_cost),
               "--library", lib if lib in ("chefbot", "jack", "chefbot_abstract") else "chefbot"]
        if video and env == "robocasa":
            cmd.append("--video")
        if find_only:
            cmd.append("--find-only")
        if job:
            cmd += ["--job", str(REPO / "chefbot" / "jobs" / f"{job}.yaml")]
        fh = open(log, "w")
        proc = subprocess.Popen(cmd, cwd=REPO, env=child, stdout=fh, stderr=subprocess.STDOUT)
        self.jobs[jid] = {"proc": proc, "t": time.time(), "dish": dish, "slug": slug, "log": log, "cmd": " ".join(cmd[2:]),
                          "find": None, "job": None, "run": None, "name": job or f"web_{slug}", "find_only": find_only,
                          "given_job": bool(job)}
        self.latest = jid  # the cook both pages follow, whichever started it
        if job:  # a recipe from the book: its search (if it came from the web) is already done
            e = book.entry_for(REPO / "chefbot" / "jobs" / f"{job}.yaml") or {}
            self.jobs[jid]["find"] = Path(e["find_run"]) if e.get("find_run") and Path(e["find_run"]).exists() else None
        return jid

    def live(self, jid: str) -> dict:
        j = self.jobs.get(jid)
        if not j:
            return {"error": "no such run"}
        t0 = j["t"] - 2
        if not j["find"] and not j.get("given_job"):
            finds = [p for p in (REPO / "recipe_planning" / "runs" / "find").glob("*") if p.is_dir() and p.stat().st_ctime >= t0]
            j["find"] = max(finds, key=lambda p: p.stat().st_ctime) if finds else None
        jobf = REPO / "chefbot" / "jobs" / f"{j['name']}.yaml"
        j["job"] = jobf if jobf.exists() and (j.get("given_job") or jobf.stat().st_mtime >= t0) else None
        if not j["run"]:
            runs = [p for p in (REPO / "runs").glob(f"*_{j['name']}_*") if (p / "start.json").exists() and p.stat().st_ctime >= t0]
            j["run"] = max(runs, key=lambda p: p.stat().st_ctime) if runs else None
        try:
            data = build(j["run"], j["find"], j["job"], j["dish"])
            data["story"] = self.story(j["run"], j["job"], j["find"], j["dish"])
        except Exception as exc:  # a file half-written this instant: the next poll reads it whole
            data = {"steps": [], "maps": {}, "fixtures": {}, "header": {}, "retry": f"{type(exc).__name__}: {exc}"}
        log = j["log"].read_text(errors="replace") if j["log"].exists() else ""
        stage = re.findall(r"^== (.+)$", log, re.M)
        code = j["proc"].poll()
        if code not in (None, 0):  # the cook stopped: its reason, as a red step where the trajectory ends
            tail = [x for x in log.splitlines() if x.strip() and not x.startswith(" ") and not x.startswith("==")]
            why = tail[-1] if tail else f"exit {code}"
            last = data["steps"][-1]["section"] if data.get("steps") else "recipe"
            data["steps"].append({"key": "stopped", "num": len(data["steps"]) + 1, "section": last, "role": "code",
                                  "title": "The run stopped", "meta": stage[-1] if stage else "", "bad": True, "turn": None,
                                  "summary": why, "src": "chefbot/scripts/cook.py",
                                  "cells": [{"role": "code", "head": "why", "body": why, "bad": True},
                                            {"role": "code", "head": "cook.py output", "body": log[-4000:], "fold": True}]})
            data["error"] = why
        data["live"] = {"id": jid, "running": code is None, "exit": code, "stage": stage[-1] if stage else "starting",
                        "job": j["name"] if j["job"] else None, "find_only": j.get("find_only"),
                        "run": str(j["run"]) if j["run"] else None,
                        "log": "\n".join(log.splitlines()[-12:]), "cmd": j["cmd"]}
        return data

    def stop(self, jid: str) -> None:
        j = self.jobs.get(jid)
        if j and j["proc"].poll() is None:
            j["proc"].terminate()

    # -- the code page --
    def files(self) -> list[str]:
        out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
        return [f for f in out if not HIDDEN.search(f)]

    def file(self, path: str) -> str | None:
        if path not in set(self.files()):
            return None
        p = REPO / path
        if not p.is_file() or p.stat().st_size > 2_000_000:
            return None
        return p.read_text(errors="replace")

    def grep(self, q: str) -> list[dict]:
        if not q or len(q) < 2:
            return []
        out = subprocess.run(["git", "grep", "-n", "-I", "-F", "--", q], cwd=REPO, capture_output=True, text=True).stdout
        rows = []
        for line in out.splitlines():
            f, _, rest = line.partition(":")
            n, _, text = rest.partition(":")
            if HIDDEN.search(f):
                continue
            rows.append({"file": f, "line": int(n), "text": text[:240]})
            if len(rows) >= 300:
                break
        return rows


def handler(srv: Server):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", code=200):
            data = body if isinstance(body, bytes) else (json.dumps(body, default=str) if ctype == "application/json" else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") or ctype.endswith("json") else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _media(self, p: Path):
            size = p.stat().st_size
            rng = self.headers.get("Range")
            a, b = 0, size - 1
            if rng and rng.startswith("bytes="):
                s, _, e = rng[6:].partition("-")
                a = int(s) if s else 0
                b = int(e) if e else size - 1
            b = min(b, size - 1, a + 8_000_000)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1))
            if rng:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(a)
                self.wfile.write(f.read(b - a + 1))

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(_page("front.html"), "text/html")
                if u.path == "/back":
                    return self._send(_page("run_live.html"), "text/html")
                if u.path == "/api/book":
                    return self._send(book.shelves(srv.runs()))
                if u.path == "/api/kitchen":
                    return self._send(srv.kitchen())
                if u.path == "/api/pantry":
                    return self._send(book.pantry(srv.runs()))
                if u.path == "/api/recipe":
                    r = book.recipe(q.get("job", ""))
                    if r:
                        last = next((x for x in srv.runs() if x.get("task") == r["job"] and x.get("env") == "robocasa" and x.get("done")), None)
                        r["last"] = {"run": last["name"], "path": last["path"], "success": last.get("success"), "video": last.get("video")} if last else None
                    return self._send(r or {"error": "no such recipe"}, code=200 if r else 404)
                if u.path == "/thumb":
                    p = Path(q.get("path", ""))
                    t = book.thumb(p) if srv.allowed(p) and (p / "start.json").exists() else None
                    return self._media(t) if t else self._send({"error": "no"}, code=404)
                if u.path == "/code":
                    return self._send(_page("run_live_code.html"), "text/html")
                if u.path == "/api/runs":
                    return self._send(srv.runs())
                if u.path == "/api/run":
                    p = Path(q.get("path", ""))
                    if not srv.allowed(p) or not (p / "start.json").exists():
                        return self._send({"error": "not a run folder"}, code=404)
                    return self._send(srv.state(p))
                if u.path == "/api/live":
                    return self._send(srv.live(q.get("id", "")))
                if u.path == "/api/active":  # the newest cook started from either page: the other page follows it
                    j = srv.jobs.get(getattr(srv, "latest", None) or "")
                    if not j:
                        return self._send({})
                    return self._send({"id": srv.latest, "running": j["proc"].poll() is None, "dish": j["dish"],
                                       "name": j["name"], "find_only": j.get("find_only"), "t": j["t"]})
                if u.path == "/media":
                    p = Path(q.get("path", ""))
                    if not srv.allowed(p) or not p.is_file() or p.suffix not in (".mp4", ".jpg", ".png"):
                        return self._send({"error": "no"}, code=404)
                    return self._media(p)
                if u.path == "/api/files":
                    return self._send(srv.files())
                if u.path == "/api/file":
                    t = srv.file(q.get("path", ""))
                    return self._send({"path": q.get("path"), "text": t} if t is not None else {"error": "not shown"},
                                      code=200 if t is not None else 404)
                if u.path == "/api/grep":
                    return self._send(srv.grep(q.get("q", "")))
                return self._send({"error": "not found"}, code=404)
            except BrokenPipeError:
                pass
            except Exception as exc:
                return self._send({"error": f"{type(exc).__name__}: {exc}"}, code=500)

        def do_POST(self):
            u = urlparse(self.path)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            try:
                if u.path == "/api/cook":
                    dish = str(body.get("dish") or "").strip()
                    if not dish:
                        return self._send({"error": "type a dish"}, code=400)
                    jid = srv.start_cook(dish, body.get("env") or "robocasa", int(body.get("seed") or 0),
                                         min(float(body.get("max_cost") or 3), 10.0), bool(body.get("video")),
                                         body.get("library") or "chefbot")
                    return self._send({"id": jid})
                if u.path == "/api/find":  # the front: download a recipe and map it onto the kitchen, then wait
                    dish = str(body.get("dish") or "").strip()
                    if not dish:
                        return self._send({"error": "type a dish"}, code=400)
                    return self._send({"id": srv.start_cook(dish, "robocasa", 0, 3.0, False, "chefbot", find_only=True)})
                if u.path == "/api/start":  # the front: cook a recipe from the book
                    name = str(body.get("job") or "")
                    if not re.fullmatch(r"[a-z0-9_]+", name) or not (REPO / "chefbot" / "jobs" / f"{name}.yaml").exists():
                        return self._send({"error": "no such recipe"}, code=400)
                    jid = srv.start_cook(name.removeprefix("web_").replace("_", " "), "robocasa", int(body.get("seed") or 0),
                                         min(float(body.get("max_cost") or 3), 10.0), bool(body.get("video", True)),
                                         body.get("library") if body.get("library") in ("chefbot", "chefbot_abstract") else "chefbot",
                                         job=name)
                    return self._send({"id": jid})
                if u.path == "/api/stop":
                    srv.stop(body.get("id", ""))
                    return self._send({"ok": True})
            except Exception as exc:
                return self._send({"error": f"{type(exc).__name__}: {exc}"}, code=500)
            return self._send({"error": "not found"}, code=404)

    return H


def _page(name: str) -> str:
    """Read on each request, so an edit to the page shows on reload."""
    return Path(__file__).with_name(name).read_text()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="more folders to list runs from (this checkout's runs/ always)")
    ap.add_argument("--dotenv", type=Path, default=None, help="the .env with OPENROUTER_API_KEY (default: this checkout's, else ../../ChefBot/.env)")
    ap.add_argument("--python", default=sys.executable, help="the python that runs cook.py")
    a = ap.parse_args(argv)
    dotenv = a.dotenv or next((p for p in (REPO / ".env", REPO.parents[1] / "ChefBot" / ".env") if p.exists()), None)
    srv = Server([REPO / "runs"] + list(a.runs), dotenv, a.python)
    print(f"run viewer: http://{a.host}:{a.port}   code: http://{a.host}:{a.port}/code   (.env: {'found' if dotenv else 'none: Run will fail'})")
    ThreadingHTTPServer((a.host, a.port), handler(srv)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
