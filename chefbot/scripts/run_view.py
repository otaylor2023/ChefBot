"""Inspect agent runs like Harbor's viewer: a list of runs, and for each run its trajectory turn by turn next to the
state of the kitchen at that turn, what the agent was told, the plan, the robot on a map, the success check, and the
video (seeked to the turn).

    python -m chefbot.scripts.run_view runs/<run>                # -> runs/<run>/view.html
    python -m chefbot.scripts.run_view runs/<run> --open
    python -m chefbot.scripts.run_view runs                      # -> runs/index.html, every run (and its view.html)

It only reads what a run already saved (run_agent.py writes all of it):
  start.json / end.json   the kitchen at the start and the end, models, config, totals, ground truth
  run.jsonl               every action with its world_diff and plan_diff, checks, plan edits, events
  planner.json            the planner's calls (messages, transcript, plan)
  requests/NNNN.json      each executor LLM call: the messages it was sent, its reply, tokens and cost
  checks/NNNN.json        each done_when check: the kitchen state it was judged on and the judge's reply
  video.mp4 + video_marks.json   robocasa --video: where each turn starts in the video
The kitchen at turn N is rebuilt from start.json by applying the world diffs of turns 1..N, and the page says
whether that rebuild lands on end.json's kitchen.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import webbrowser
from pathlib import Path

import yaml

from chefbot.environments.success import check_success

REPO = Path(__file__).resolve().parents[2]


def _load(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content if isinstance(content, str) else json.dumps(content, indent=1, ensure_ascii=False)


def _msgs(messages) -> list[dict]:
    out = []
    for m in messages or []:
        d = {"role": m.get("role"), "text": _text(m.get("content"))}
        if m.get("tool_calls"):
            d["calls"] = [{"name": c["function"]["name"], "args": c["function"].get("arguments")} for c in m["tool_calls"]]
        out.append(d)
    return out


def _bare(line: str) -> str:
    """A world line without its timers ('burner_1: on (for 3:34)' -> 'burner_1: on'): diffs skip timer-only changes."""
    return re.sub(r"\s*\([^)]*\)", "", line)


def apply_diff(world: list[str], diff: list[str]) -> list[str]:
    """world_diff lines are '- old line' and '+ new line'; a new line takes the place of the first line it replaces.
    A removed line is found with its timers ignored, since its timer has moved on since it was last logged."""
    out, holes = list(world), []
    for d in diff:
        sign, line = d[:1], d[2:]
        hit = next((i for i, w in enumerate(out) if w is not None and _bare(w) == _bare(line)), None) if sign == "-" else None
        if hit is not None:
            out[hit] = None
            holes.append(hit)
        elif sign == "+":
            if holes:
                out[holes.pop(0)] = line
            else:
                out.append(line)
    return [x for x in out if x is not None]


def _rules(start: dict) -> dict | None:
    try:
        job = yaml.safe_load(Path(start["task_file"]).read_text())
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return None
    section = job.get(start.get("env") or "symbolic") or job.get("symbolic") or {}
    return section.get("success")


def _goal(rules: dict | None, world: list[str], called: list[str], outcome=None) -> dict | None:
    """The success check on this kitchen: each require and forbid pattern with the lines it matches."""
    if not rules:
        return None
    alt = rules["any_of"][0] if "any_of" in rules else rules
    verdict = check_success(rules, world, called, outcome)
    return {"success": verdict["success"], "missing": verdict["missing"], "forbidden": verdict["forbidden_present"],
            "require": [[p, [w for w in world if re.search(p, w)]] for p in alt.get("require", [])],
            "forbid": [[p, [w for w in world if re.search(p, w)]] for p in alt.get("forbid", [])]}


def _plan_steps(plan: dict | None) -> list[dict]:
    return [{"id": s["id"], "goal": s.get("goal"), "done_when": s.get("done_when"), "depends_on": s.get("depends_on") or [],
             "deadline": s.get("deadline"), "status": "pending", "notes": []} for s in (plan or {}).get("steps", [])]


def find_run_for(run: Path, start: dict) -> tuple[Path | None, str | None]:
    """The recipe_planning/runs/find/<run> the job came from, and what the user typed (cook.py's prompt, if any).
    Looked up in order: a cook run that names this run; the job file's header ('Made by web_job.py from <find run>');
    a find run whose recipe url is the job's source url."""
    for s in sorted(glob.glob(str(run.parent / "cook" / "*" / "summary.json")), reverse=True):
        c = _load(Path(s), {})
        if c.get("run") and Path(c["run"]).name == run.name and c.get("find_run") and Path(c["find_run"]).is_dir():
            return Path(c["find_run"]), c.get("dish")
    try:
        text = (REPO / start["task_file"]).read_text() if not Path(start["task_file"]).is_absolute() else Path(start["task_file"]).read_text()
    except (OSError, KeyError, TypeError):
        return None, None
    m = re.search(r"from (\S*recipe_planning/runs/find/[^\s:]+)", text)
    if m:
        p = Path(m.group(1))
        p = p if p.is_absolute() else REPO / p
        if p.is_dir():
            return p, None
    try:
        url = (yaml.safe_load(text).get("source") or {}).get("url")
    except yaml.YAMLError:
        url = None
    if url:
        for d in sorted(glob.glob(str(REPO / "recipe_planning" / "runs" / "find" / "*")), reverse=True):
            if (_load(Path(d) / "recipe.meta.json", {}) or {}).get("url") == url and Path(d).name[:17] <= run.name[:17]:
                return Path(d), None
    return None, None


def origin(run: Path, start: dict) -> dict | None:
    """Everything before the robot's first turn: the user's words, the web search, the pages checked, the translation,
    the extraction, the kitchen mapping and the job (trace_view.py reads the same files for the cook trace)."""
    from chefbot.scripts.trace_view import find_stages
    find, typed = find_run_for(run, start)
    try:
        job = yaml.safe_load(Path(start["task_file"]).read_text()) if Path(start["task_file"]).is_absolute() \
            else yaml.safe_load((REPO / start["task_file"]).read_text())
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        job = None
    if not find and not job:
        return None
    stages = find_stages(find) if find else []
    meta = _load(find / "recipe.meta.json", {}) if find else {}
    for s in stages:
        if s["id"] == "extract_check":
            r = _load(next(iter(sorted(find.glob("steps__*/result.json"))), Path("-")), {}) or {}
            s["recipe_steps"] = [{"id": x.get("id"), "verb": x.get("verb"), "quote": (x.get("evidence") or {}).get("quote"),
                                  "prov": (x.get("evidence") or {}).get("prov")} for x in (r.get("recipe") or {}).get("steps", [])]
        s.pop("job", None)
    section = (job or {}).get(start.get("env") or "symbolic") or {}
    return {"find_run": str(find.relative_to(REPO)) if find and find.is_relative_to(REPO) else (str(find) if find else None),
            "typed": typed, "dish": meta.get("dish"), "chosen": meta, "stages": stages,
            "job": {"file": start.get("task_file"), "user": (job or {}).get("user"), "goal": (job or {}).get("goal"),
                    "source": (job or {}).get("source"), "prompt": (job or {}).get("prompt"),
                    "objects": section.get("objects"), "success": section.get("success")} if job else None}


def load_run(run: Path) -> dict:
    start, end = _load(run / "start.json", {}), _load(run / "end.json", {})
    events = [json.loads(line) for line in (run / "run.jsonl").read_text().splitlines() if line.strip()] \
        if (run / "run.jsonl").exists() else []
    planner = _load(run / "planner.json", {})
    rules = _rules(start)
    requests = {}
    system = tools = None
    for f in sorted(glob.glob(str(run / "requests" / "*.json"))):
        q = _load(Path(f), {})
        msgs = q.get("messages") or []
        if system is None and msgs:
            system = _text(msgs[0].get("content"))
            tools = [{"name": t["function"]["name"], "description": t["function"].get("description", "")}
                     for t in q.get("tools", [])]
        resp = q.get("response") or {}
        usage = resp.get("usage") or {}
        msg = ((resp.get("choices") or [{}])[0].get("message")) or {}
        requests[q.get("turn")] = {"state": _text(msgs[-1].get("content")) if msgs else "", "window": _msgs(msgs[1:-1]),
                                   "reply": msg.get("content") or "", "calls": _msgs([msg])[0].get("calls", []) if msg else [],
                                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                                   "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                   "cost": usage.get("cost") if usage.get("cost") is not None else usage.get("cost_usd")}

    calls_by_turn = {}
    for c in planner.get("calls", []):
        calls_by_turn.setdefault(c.get("turn") or 0, []).append(c)
    plan = _plan_steps((planner.get("calls") or [{}])[0].get("plan") if planner.get("calls") else start.get("reference_plan"))
    world = list(start.get("world") or [])
    pose, path, called = None, [], []
    turns: dict[int, dict] = {}

    def turn(n: int) -> dict:
        return turns.setdefault(n, {"turn": n, "checks": [], "edits": [], "events": []})

    for e in events:
        n = e.get("turn") or 0
        t = turn(n)
        kind = e["kind"]
        if kind == "action":
            t.update({k: e.get(k) for k in ("t", "step", "reasoning", "tool", "args", "result", "data", "world_diff",
                                             "plan_diff", "duration_s", "wall_s", "extra_calls")})
            t["world_before"] = world
            world = apply_diff(world, e.get("world_diff") or [])
            if e["result"].get("success") is not False:
                called.append(e["tool"])
            data = e.get("data") if isinstance(e.get("data"), dict) else {}
            new = data.get("pose") if isinstance(data.get("pose"), dict) else None
            to = (e.get("args") or {}).get("place") or (e.get("args") or {}).get("id")
            if data.get("path"):           # robocasa: the planned path
                path.append({"turn": n, "to": to, "points": data["path"]})
            elif new and pose and (new["x"], new["y"]) != (pose["x"], pose["y"]):   # symbolic: a straight hop
                path.append({"turn": n, "to": to, "points": [[pose["x"], pose["y"]], [new["x"], new["y"]]]})
            if new:
                pose = new
            for d in e.get("events") or []:
                t["events"].append(d)
        elif kind == "plan_edit":
            change = e.get("change") or ""
            t["edits"].append({"step": e.get("step"), "change": change, "reason": e.get("reason")})
            m = re.match(r"status: (\S+) -> (\S+)", change)
            if change.startswith("new plan") and calls_by_turn.get(n):
                newer = calls_by_turn[n].pop(0)
                if newer.get("plan"):
                    plan = _plan_steps(newer["plan"])
                    t["plan_call"] = newer
            for s in plan:
                if s["id"] == e.get("step"):
                    if m:
                        s["status"] = m.group(2)
                    elif change.startswith("note"):
                        s["notes"] = s["notes"] + [change[5:].strip(": ")]
                    elif change.startswith("added") or change.startswith("new step"):
                        pass
        elif kind == "check":
            c = _load(run / e["file"], {}) if e.get("file") else {}
            t["checks"].append({**{k: e.get(k) for k in ("step", "condition", "passed", "reason", "source")},
                                "observation": c.get("observation"), "judge": c.get("judge_reply")})
        elif kind == "planner":
            t["planner"] = {k: e.get(k) for k in ("call", "accepted", "refused", "questions", "rejected", "cost_usd")}
        else:
            t["events"].append(e)
        t["world"] = world
        t["plan"] = [dict(s) for s in plan]
        t["pose"] = pose
        t["paths"] = len(path)
        t["called"] = list(called)

    for n, t in turns.items():
        t["request"] = requests.get(n)
        t["goal"] = _goal(rules, t.get("world") or [], t.get("called") or [])
        t.pop("called", None)
    if 0 in turns or planner.get("calls"):
        t0 = turn(0)
        t0.setdefault("world", list(start.get("world") or []))
        t0["planning"] = [{"kind": c.get("kind"), "reason": c.get("reason"), "turn": c.get("turn"), "cost": c.get("cost_usd"),
                           "messages": _msgs(c.get("messages")), "transcript": c.get("transcript"), "plan": c.get("plan"),
                           "rejected": c.get("rejected"), "refused": c.get("refused"), "questions": c.get("questions")}
                          for c in planner.get("calls", [])]
        t0["request_text"] = planner.get("request")

    end_world = end.get("world") or []
    rebuilt = sorted(map(_bare, world)) == sorted(map(_bare, end_world))
    marks = _load(run / "video_marks.json", {})
    return {"name": run.name, "dir": str(run), "task": start.get("task"), "task_file": start.get("task_file"),
            "env": start.get("env"), "seed": start.get("seed"), "models": start.get("models"), "config": start.get("config"),
            "git": start.get("git_commit"), "agent": start.get("agent"), "disturbances": start.get("disturbances"),
            "outcome": end.get("outcome"), "summary": end.get("summary"), "totals": end.get("totals"),
            "ground_truth": end.get("ground_truth"), "rules": rules, "goal_end": _goal(rules, end_world, called, end.get("outcome")),
            "world_start": start.get("world"), "world_end": end_world, "rebuilt_ok": rebuilt,
            "system": system, "tools": tools, "paths": path, "origin": origin(run, start),
            "video": "video.mp4" if (run / "video.mp4").exists() else None, "marks": marks.get("marks") or [],
            "reports": [f for f in ("report.html", "conversation.html") if (run / f).exists()],
            "turns": [turns[k] for k in sorted(turns)]}


def build(run: Path) -> Path:
    data = load_run(run)
    out = run / "view.html"
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    out.write_text(PAGE.replace("__DATA__", blob).replace("__TITLE__", f"{data['task']} run"))
    return out


def summary_row(run: Path) -> dict | None:
    start, end = _load(run / "start.json"), _load(run / "end.json", {})
    if not start:
        return None
    gt, tt = end.get("ground_truth") or {}, end.get("totals") or {}
    return {"name": run.name, "task": start.get("task"), "env": start.get("env"), "seed": start.get("seed"),
            "agent": (start.get("agent") or {}).get("name"), "model": (start.get("models") or {}).get("agent"),
            "outcome": end.get("outcome") or "(no end)", "success": gt.get("success"),
            "missing": gt.get("missing"), "forbidden": gt.get("forbidden_present"),
            "turns": tt.get("turns"), "errors": tt.get("errors"), "check_failures": tt.get("check_failures"),
            "cost": tt.get("cost_usd"), "sim_s": tt.get("sim_s"), "wall_s": tt.get("wall_s"),
            "video": (run / "video.mp4").exists(), "date": run.name[:17]}


def build_index(runs_dir: Path, views: bool = True) -> Path:
    rows = []
    for d in sorted(runs_dir.iterdir(), reverse=True):
        if d.is_dir() and (d / "start.json").exists():
            row = summary_row(d)
            if row:
                if views and (not (d / "view.html").exists() or (d / "view.html").stat().st_mtime < (d / "run.jsonl").stat().st_mtime):
                    try:
                        build(d)
                    except Exception as exc:  # an old run in an older format: list it, without a page
                        row["view_error"] = f"{type(exc).__name__}: {exc}"
                row["view"] = (d / "view.html").exists()
                rows.append(row)
    out = runs_dir / "index.html"
    blob = json.dumps(rows, ensure_ascii=False, default=str).replace("</", "<\\/")
    out.write_text(INDEX.replace("__DATA__", blob))
    return out


STYLE = r"""
:root{--bg:#f5f6f4;--panel:#ffffff;--ink:#1c201d;--mute:#667068;--line:#dfe3de;--soft:#eef1ed;
--acc:#2563a8;--accbg:#e3edf8;--ok:#2c7a47;--okbg:#e2f3e6;--bad:#b3362d;--badbg:#fbe9e7;--warn:#946200;--warnbg:#fbf1d9;
--llm:#6a4fc9;--llmbg:#efeafd;--sans:"Inter",-apple-system,system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141714;--panel:#1c201d;--ink:#e7ebe6;--mute:#97a197;
--line:#2f3530;--soft:#232824;--acc:#7fb0e8;--accbg:#1d2b3b;--ok:#7dd197;--okbg:#1c3324;--bad:#f2948b;--badbg:#3b2220;
--warn:#e6bb5c;--warnbg:#382d14;--llm:#b3a1f5;--llmbg:#2a2440;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#141714;--panel:#1c201d;--ink:#e7ebe6;--mute:#97a197;--line:#2f3530;--soft:#232824;
--acc:#7fb0e8;--accbg:#1d2b3b;--ok:#7dd197;--okbg:#1c3324;--bad:#f2948b;--badbg:#3b2220;--warn:#e6bb5c;--warnbg:#382d14;
--llm:#b3a1f5;--llmbg:#2a2440;color-scheme:dark}
*{box-sizing:border-box}html,body{margin:0}body{background:var(--bg);color:var(--ink);font:13.5px/1.5 var(--sans)}
a{color:var(--acc)}h1{font-size:19px;margin:0;text-wrap:balance}h2{font-size:14px;margin:0 0 8px}
.mute{color:var(--mute)}.mono{font-family:var(--mono);font-size:12px}
.pill{display:inline-block;font:600 11px var(--sans);padding:2px 8px;border-radius:99px;white-space:nowrap;letter-spacing:.02em}
.p-ok{background:var(--okbg);color:var(--ok)}.p-bad{background:var(--badbg);color:var(--bad)}.p-warn{background:var(--warnbg);color:var(--warn)}
.p-llm{background:var(--llmbg);color:var(--llm)}.p-acc{background:var(--accbg);color:var(--acc)}.p-mute{background:var(--soft);color:var(--mute)}
pre{font:12px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--soft);border:1px solid var(--line);
border-radius:6px;padding:8px 10px;margin:4px 0;max-height:440px;overflow:auto}
details>summary{cursor:pointer;color:var(--mute)}details>summary b{color:var(--ink)}
input[type=search],select{font:13px var(--sans);padding:6px 9px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
button{font:12.5px var(--sans);border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:6px;padding:4px 10px;cursor:pointer}
button:hover{border-color:var(--acc)}button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:11.5px;letter-spacing:.03em;text-transform:uppercase}
.num{text-align:right;font-variant-numeric:tabular-nums}
"""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>""" + STYLE + r"""
/* layout: header, a turn strip, then trajectory (left) and the state at the selected turn (right, sticky) */
header{background:var(--panel);border-bottom:1px solid var(--line);padding:14px max(16px,env(safe-area-inset-left,0px)) 10px}
.hrow{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.facts{display:flex;gap:16px;flex-wrap:wrap;margin-top:6px;color:var(--mute);font-size:12.5px}
.facts b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.strip{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding:8px 16px}
.cells{display:flex;gap:1px;height:26px;align-items:stretch}.cell{flex:1;min-width:2px;background:var(--soft);border-radius:2px;cursor:pointer;position:relative}
.cell.fail{background:var(--bad)}.cell.ck{background:var(--ok)}.cell.ckno{background:var(--warn)}.cell.plan{background:var(--llm)}
.cell.sel{outline:2px solid var(--ink);z-index:1}.cell.move{background:var(--accbg)}
.steps{display:flex;gap:1px;height:8px;margin-top:2px}.steps div{flex:1;min-width:2px;border-radius:1px}
.ctl{display:flex;gap:8px;align-items:center;margin-top:6px;flex-wrap:wrap;font-size:12px}.ctl .mute{margin-left:auto}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:14px;padding:14px 16px 60px}
.traj{min-width:0}.state{min-width:0;position:sticky;top:96px;align-self:start;max-height:calc(100vh - 106px);overflow:auto}
.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:12px}
.turn{border:1px solid transparent;border-radius:8px;padding:6px 8px;cursor:pointer;display:grid;grid-template-columns:44px 1fr auto;gap:8px}
.turn:hover{background:var(--soft)}.turn.sel{background:var(--panel);border-color:var(--acc)}
.tn{font:600 11.5px var(--mono);color:var(--mute);padding-top:2px}.call{font:12.5px var(--mono);word-break:break-word}
.msg{color:var(--mute);font-size:12.5px}.res-bad{color:var(--bad)}.why{font-size:12.5px;margin:2px 0}
.detail{grid-column:1/-1;cursor:auto;margin-top:4px}.lbl{font:600 10.5px var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--mute);margin:10px 0 2px}
.tabs{display:flex;gap:2px;border-bottom:1px solid var(--line);margin-bottom:10px;flex-wrap:wrap}
.tabs button{border:0;border-bottom:2px solid transparent;border-radius:0;background:none;padding:6px 10px;color:var(--mute)}
.tabs button.on{color:var(--ink);border-bottom-color:var(--acc);font-weight:600}
.wl{font:12px/1.6 var(--mono);white-space:pre-wrap;word-break:break-word}.wl div{padding:0 6px;border-radius:3px}
.wl .add{background:var(--okbg);color:var(--ok)}.wl .del{background:var(--badbg);color:var(--bad);text-decoration:line-through}
.wl .hl{background:var(--warnbg)}.grp{color:var(--mute);font:600 10.5px var(--sans);letter-spacing:.06em;text-transform:uppercase;margin:8px 0 2px 6px}
.pstep{display:grid;grid-template-columns:34px 1fr auto;gap:8px;padding:5px 6px;border-radius:6px}.pstep.active{background:var(--accbg)}
.st-done{color:var(--ok)}.st-active{color:var(--acc)}.st-failed,.st-blocked{color:var(--bad)}.st-pending,.st-skipped{color:var(--mute)}
.goal div{display:flex;gap:8px;align-items:baseline;padding:3px 0}.goal code{font:12px var(--mono)}
video{width:100%;border-radius:8px;background:#000;display:block}svg text{font:10px var(--sans);fill:var(--mute)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.m{border-left:3px solid var(--line);padding:4px 0 4px 10px;margin:8px 0}.m .who{font:600 10.5px var(--sans);letter-spacing:.06em;text-transform:uppercase}
.m.user{border-color:var(--acc)}.m.user .who{color:var(--acc)}.m.assistant{border-color:var(--llm)}.m.assistant .who{color:var(--llm)}
.m.tool{border-color:var(--ok)}.m.tool .who{color:var(--ok)}.m.system .who,.m.code .who{color:var(--mute)}.m.code{border-color:var(--warn)}
.ask{font-size:16px;font-weight:600;margin:2px 0}.say{white-space:pre-wrap;margin:2px 0}
.stg{border-top:1px solid var(--line);padding:10px 0 4px}.stg:first-of-type{border-top:0}.stg h3{font-size:13.5px;margin:0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.stg h3 .n{font:600 11px var(--mono);color:var(--mute)}.stg .meta{color:var(--mute);font-size:12px;font-weight:400}
.tb td,.tb th{padding:4px 6px;font-size:12.5px}.tb tr.pick td{background:var(--okbg)}.tb .mono{font-size:11.5px;word-break:break-all}.tb td{word-break:break-word}
#prelude.sel{border-color:var(--acc)}
@media (max-width:980px){.grid{grid-template-columns:1fr}.state{position:static;max-height:none}.two{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style></head><body>
<header><div class="hrow"><h1 id="title"></h1><span id="verdict"></span><span id="links" class="mute"></span></div><div class="facts" id="facts"></div><div id="sumline" class="mute" style="margin-top:4px"></div></header>
<div class="strip"><div class="cells" id="cells" role="listbox" aria-label="turns"></div><div class="steps" id="stepband"></div>
<div class="ctl"><button id="prev" title="previous turn (←)">‹ prev</button><button id="next" title="next turn (→)">next ›</button>
<button id="nextbad" title="next failed action or check (f)">next problem</button><input type="search" id="q" placeholder="filter turns: tool, step, word" aria-label="filter turns">
<label><input type="checkbox" id="onlybad"> problems only</label><span class="mute" id="legend"></span></div></div>
<div class="grid"><div class="traj"><div id="pre"></div><div id="traj"></div></div><div class="state"><div id="vbox"></div><div id="state"></div></div></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const R=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>c==null?'':'$'+Number(c).toFixed(c<0.01?4:3);
const dur=s=>s==null?'':`${Math.floor(s/60)}:${String(Math.round(s%60)).padStart(2,'0')}`;
const pre=s=>`<pre>${esc(typeof s==='string'?s:JSON.stringify(s,null,1))}</pre>`;
const fold=(l,b,o)=>`<details${o?' open':''}><summary>${l}</summary>${b}</details>`;
const T=R.turns, byN={};T.forEach((t,i)=>{t.i=i;byN[t.turn]=t});
const bad=t=>(t.result&&t.result.success===false)||t.checks.some(c=>!c.passed);
const callText=t=>t.tool?`${t.tool}(${t.args?Object.entries(t.args).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', '):''})`:'';
const stepIds=[...new Set(T.flatMap(t=>(t.plan||[]).map(s=>s.id)))];
const PAL=['#4a86c8','#3a9c74','#b8862e','#8466c9','#2f9bb0','#b9649a','#6f9636','#5c6fcb','#a87652','#4fa39a'];
const hue=id=>PAL[Math.max(0,stepIds.indexOf(id))%PAL.length];
let sel=0,tab='kitchen',follow=true;
// header
const gt=R.ground_truth||{},tt=R.totals||{};
$('title').textContent=R.task||R.name;
$('verdict').innerHTML=gt.success==null?'<span class="pill p-mute">not judged</span>':gt.success?'<span class="pill p-ok">SUCCESS</span>':'<span class="pill p-bad">FAILURE</span>';
$('verdict').innerHTML+=` <span class="pill p-mute">${esc(R.outcome||'')}</span>`;
$('links').innerHTML=R.reports.map(f=>`<a href="${f}">${f.replace('.html','')}</a>`).join(' · ')+(R.task_file?` · job <span class="mono">${esc(R.task_file.split('/').slice(-2).join('/'))}</span>`:'');
$('facts').innerHTML=[['env',R.env],['seed',R.seed],['turns',tt.turns],['failed actions',tt.errors],['checks',`${tt.checks??''} (${tt.check_failures??0} not yet)`],
  ['sim',dur(tt.sim_s)],['wall',dur(tt.wall_s)],['cost',money(tt.cost_usd)],['tokens',tt.prompt_tokens?Math.round(tt.prompt_tokens/1000)+'k in':''],
  ['agent',(R.models||{}).agent],['judge',(R.models||{}).judge],['commit',(R.git||'').slice(0,8)]].filter(x=>x[1]!=null&&x[1]!=='').map(([k,v])=>`<span>${k} <b>${esc(v)}</b></span>`).join('');
$('sumline').innerHTML=esc(R.summary||'')+(gt.missing&&gt.missing.length?` · <span class="res-bad">missing: ${esc(gt.missing.join('; '))}</span>`:'')+(gt.forbidden_present&&gt.forbidden_present.length?` · <span class="res-bad">forbidden: ${esc(gt.forbidden_present.join('; '))}</span>`:'')+(R.rebuilt_ok?'':' · <span class="res-bad">the kitchen rebuilt from the diffs differs from end.json: the per-turn states may be off</span>');
// strip
$('cells').innerHTML=T.map(t=>{const c=t.turn===0?'plan':t.result&&t.result.success===false?'fail':t.checks.length?(t.checks.every(c=>c.passed)?'ck':'ckno'):t.tool==='go_to'?'move':'';
  return `<div class="cell ${c}" data-i="${t.i}" title="t${t.turn} ${esc(callText(t)||'planning')}"></div>`}).join('');
$('stepband').innerHTML=T.map(t=>`<div style="background:${t.step?hue(t.step):'transparent'}" title="${esc(t.step||'')}"></div>`).join('');
$('legend').innerHTML='<span class="pill p-llm">plan</span> <span class="pill p-bad">failed action</span> <span class="pill p-ok">check passed</span> <span class="pill p-warn">check not yet</span> <span class="pill p-acc">move</span> · band = plan step · keys ← → f';
const _m=ms=>(ms||[]).map(m=>({role:m.role,text:typeof m.content==='string'?m.content:JSON.stringify(m.content),calls:(m.tool_calls||[]).map(c=>({name:c.function.name,args:c.function.arguments}))}));
// chat: messages as role-labelled blocks (system prompts folded)
const pretty=a=>{try{return JSON.stringify(typeof a==='string'?JSON.parse(a):a,null,1)}catch(e){return String(a??'')}};
const parse=a=>{try{return typeof a==='string'?JSON.parse(a):a}catch(e){return null}};
function planTable(plan){
  if(!plan||!plan.steps)return '';
  return `${plan.goal?`<div class="say"><b>goal:</b> ${esc(plan.goal)}</div>`:''}<table class="tb"><tr><th>step</th><th>goal</th><th>done when</th><th>after</th><th>deadline · hint</th></tr>${plan.steps.map(x=>`<tr><td class="mono" style="color:${hue(x.id)}">${esc(x.id)}</td><td>${esc(x.goal)}</td><td class="mono">${esc(x.done_when||'')}</td><td class="mono">${esc((x.depends_on||[]).join(', '))}</td><td>${x.deadline?`<div class="mono res-bad">${esc(x.deadline)}</div>`:''}<span class="mute">${esc(x.hint||'')}</span></td></tr>`).join('')}</table>`;
}
function callView(c){
  const a=parse(c.args);
  if(c.name==='submit_plan'&&a&&a.steps) return `<div class="mono">→ submit_plan(...)</div>${planTable(a)}${fold('arguments as sent',pre(pretty(c.args)))}`;
  return pre(`→ ${c.name}(${pretty(c.args)})`);
}
function msgView(m,o={}){
  const role=m.role||'?';
  if(role==='system') return `<div class="m system">${fold(`<span class="who">system</span> <span class="mute">${o.sysNote||'the instructions, '+((m.text||'').length)+' characters'}</span>`,pre(m.text))}</div>`;
  const long=(m.text||'').length>(o.max||2500);
  const body=m.text?(role==='assistant'?`<div class="say">${esc(m.text)}</div>`:long?fold(`<span class="mute">${esc(m.text.slice(0,140))}… (${m.text.length} characters)</span>`,pre(m.text),o.open):pre(m.text)):'';
  return `<div class="m ${esc(role)}"><div class="who">${esc(o.label||role)}</div>${body}${(m.calls||[]).map(callView).join('')}</div>`;
}
const chat=(ms,o={})=>ms.map(m=>msgView(m,o)).join('');
function stageHead(n,who,title,meta){return `<h3><span class="n">${n}</span><span class="pill ${who==='llm'?'p-llm':who==='user'?'p-acc':'p-mute'}">${who==='llm'?'LLM':who}</span>${esc(title)}<span class="meta">${meta||''}</span></h3>`}
function prelude(){
  const O=R.origin||{},S=O.stages||[],t0=byN[0];let n=0,h='';
  const step=(who,title,meta,body,id)=>{n++;h+=`<div class="stg"${id?` id="${id}"`:''}>${stageHead(n,who,title,meta)}${body}</div>`};
  const llmMeta=s=>[s.model&&String(s.model).split('/').pop(),s.latency&&Number(s.latency).toFixed(1)+'s',money(s.cost)].filter(Boolean).join(' · ');
  const typed=O.typed||O.dish;
  if(typed) step('user','What you asked for','',`<div class="m user"><div class="who">user</div><div class="ask">${esc(typed)}</div></div>${O.typed?'<p class="mute">typed to cook.py; find_recipe.py takes the dish from it</p>':'<p class="mute">the dish given to find_recipe.py</p>'}`);
  S.forEach(s=>{
    if(s.id==='search'){const p=parse(s.reply)||{},ws=((s.extra||{})['web searches']||{}).web_search_requests;
      step('llm','Search the web for recipe pages',llmMeta(s)+(ws?` · ${ws} web searches`:''),
        chat(s.messages)+`<div class="m assistant"><div class="who">assistant</div><div class="say">${esc((p.candidates||[]).length)} pages found${p.language?', language '+esc(p.language):''}:</div><table class="tb">${(p.candidates||[]).map((c,i)=>`<tr><td class="mono">${i}</td><td>${esc(c.site||'')}<div class="mono"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.url)}</a></div></td><td class="mute">${esc(c.why||'')}</td></tr>`).join('')}</table>${fold('raw reply',pre(s.reply))}</div>`)}
    else if(s.id==='pages'){const ch=s.chosen||{};
      step('code','Open each page and keep the ones with a real recipe','find.py',`<p class="mute">${esc(s.what)}</p><table class="tb"><tr><th>#</th><th>page</th><th>kept</th><th>why</th><th class="num">ingr.</th><th class="num">steps</th><th class="num">name match</th></tr>${(s.table||[]).map(c=>`<tr class="${c.url===ch.url?'pick':''}"><td class="mono">${esc(c.rank)}</td><td>${esc(c.site||'')}<div class="mono"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.url)}</a></div></td><td>${c.kept?'<span class="pill p-ok">kept</span>':'<span class="pill p-mute">no</span>'}</td><td class="${c.kept?'':'mute'}">${esc(c.reason||'')}</td><td class="num">${esc(c.n_ingredients??'')}</td><td class="num">${esc(c.n_steps??'')}</td><td class="num">${esc(c.match??'')}</td></tr>`).join('')}</table>`+
        (ch.url?`<div class="m code"><div class="who">chosen</div><div class="say"><b>${esc(ch.title||'')}</b> · <a href="${esc(ch.url)}" target="_blank" rel="noopener">${esc(ch.url)}</a></div><div class="mute">read from its ${esc(ch.source||'')} recipe data${ch.recipeYield?' · serves '+esc(ch.recipeYield):''}${ch.totalTime?' · '+esc(ch.totalTime):''}</div></div>`:''))}
    else if(s.id==='translate'){const c=s.check||{};
      step('llm','Translate the recipe into English',llmMeta(s),chat(s.messages,{max:400})+msgView({role:'assistant',text:s.reply})+`<p class="${c.passed?'mute':'res-bad'}">code check: ${esc(c.what)} · ${c.passed?'passed':'FAILED'}</p>`)}
    else if(s.id.startsWith('extract')&&s.id!=='extract_check'){
      step('llm',s.title,llmMeta(s),chat(s.messages,{max:400})+`<div class="m assistant"><div class="who">assistant</div>${fold(`<span class="mute">the recipe as structured JSON (${(s.reply||'').length} characters)</span>`,pre(s.reply))}</div>${s.note?`<p class="mute">${esc(s.note)}</p>`:''}${s.error?`<p class="res-bad">${esc(s.error)}</p>`:''}`)}
    else if(s.id==='extract_check'){const sm=s.summary||{};
      step('code','Check the extracted recipe','recipe_ir checker',`<p class="mute">${esc(s.what)}</p><p>status <span class="pill ${sm.status==='valid'?'p-ok':'p-warn'}">${esc(sm.status||'?')}</span> ${s.repair?`<span class="mute">repair: ${esc(typeof s.repair==='string'?s.repair:JSON.stringify(s.repair))}</span>`:''}</p>`+
        ((s.recipe_steps||[]).length?`<table class="tb"><tr><th>step</th><th>verb</th><th>from the recipe</th></tr>${s.recipe_steps.map(x=>`<tr><td class="mono">${esc(x.id)}</td><td class="mono">${esc(x.verb)}</td><td>${x.quote?esc(x.quote):`<span class="mute">(${esc(x.prov||'')})</span>`}</td></tr>`).join('')}</table>`:'')+
        ((sm.unresolved||[]).length?fold(`${sm.unresolved.length} things the recipe leaves open`,pre(sm.unresolved.map(u=>`${u.step}: ${u.message}`).join('\n'))):''))}
    else if(s.id==='map'){const c=s.check||{};
      step('llm','Map ingredients and tools onto this kitchen',llmMeta(s),chat(s.messages,{max:400})+`<div class="m assistant"><div class="who">assistant</div><table class="tb"><tr><th>in the recipe</th><th>in this kitchen</th><th>why</th></tr>${(c.items||[]).map(i=>`<tr><td>${esc(i.recipe)}</td><td class="mono">${i.kind?esc(i.kind):'<span class="mute">left out</span>'}${i.served===false?' <span class="mute">(not served)</span>':''}</td><td class="mute">${esc(i.why||'')}</td></tr>`).join('')}</table>${fold('raw reply',pre(s.reply))}</div>`+
        ((c.refused||[]).length?`<p class="res-bad">code refused: ${esc(c.refused.map(r=>r.recipe+' ('+r.problem+')').join('; '))}</p>`:'<p class="mute">code check: every kind is one this kitchen has</p>'))}
  });
  const J=O.job;
  if(J){const sc=J.success||{},alt=sc.any_of?sc.any_of[0]:sc;
    step('code','Write the kitchen job','web_job.py → '+esc((J.file||'').split('/').pop()),
      `<table class="tb">${J.source&&J.source.swapped?`<tr><td>swapped</td><td>${esc(J.source.swapped.join(', '))}</td></tr>`:''}${J.source&&J.source.left_out?`<tr><td>left out</td><td>${esc(J.source.left_out.join(', '))}</td></tr>`:''}<tr><td>kitchen objects</td><td class="mono">${esc((J.objects||[]).map(o=>o.name||o.category).join(', '))}</td></tr><tr><td>success check<div class="mute">never shown to the agents</div></td><td class="mono">require: ${esc((alt.require||[]).join(' · '))}<br>forbid: ${esc((alt.forbid||[]).join(' · '))}</td></tr></table>`+
      fold('the request it writes for the planner',pre(J.prompt||'')))}
  (t0&&t0.planning||[]).forEach(p=>{if(p.turn)return;
    step('llm','Plan the dish',`planner · ${(k=>k+(k===1?' reply':' replies'))(p.messages.filter(m=>m.role==='assistant').length)} · ${money(p.cost)}`,
      chat(p.messages,{max:1200,open:true})+((p.rejected||[]).length?fold(`<b class="res-bad">${p.rejected.length} plan(s) refused by check_plan first</b>`,pre(p.rejected)):'<p class="mute">check_plan (code) accepted the first plan: every done_when and deadline is in the kitchen\'s words.</p>'),'pre-plan')});
  if(R.system) step('llm','The executor starts','system prompt and tools, same every turn',
    msgView({role:'system',text:R.system},{sysNote:'the executor\'s instructions'})+fold(`<span class="mute">${(R.tools||[]).length} tools it can call</span>`,`<table class="tb">${(R.tools||[]).map(x=>`<tr><td class="mono">${esc(x.name)}</td><td class="mute">${esc(x.description)}</td></tr>`).join('')}</table>`)+'<p class="mute">Then turn 1 below: each turn it gets the TASK STATE, answers with one tool call, and the code runs it.</p>');
  if(!h) return '';
  return `<div class="box" id="prelude"><h2>How it started</h2>${O.find_run?`<p class="mute" style="margin-top:-4px">from <span class="mono">${esc(O.find_run)}</span></p>`:''}${h}</div>`;
}
$('pre').innerHTML=prelude();
// trajectory list
function row(t){
  if(t.turn===0) return '';
  const r=t.result||{};const ck=t.checks.map(c=>`<span class="pill ${c.passed?'p-ok':'p-warn'}">${esc(c.step)} ${c.passed?'done':'not yet'}</span>`).join(' ');
  return `<div class="turn" data-i="${t.i}"><span class="tn">t${t.turn}<br><span style="font-weight:400">${dur(t.t)}</span></span><span><span class="call">${esc(callText(t))}</span> ${r.success===false?'<span class="pill p-bad">failed</span>':''} ${ck}${t.step?` <span class="pill" style="background:var(--soft);color:${hue(t.step)}">${esc(t.step)}</span>`:''}<div class="msg ${r.success===false?'res-bad':''}">${esc(r.message||'')}</div></span><span class="mute">${money(t.request&&t.request.cost)}</span></div>`;
}
function detail(t){
  let h='<div class="detail">';
  if(t.turn===0){
    if(t.request_text) h+=`<div class="lbl">the request</div>${pre(t.request_text)}`;
    (t.planning||[]).forEach(p=>{h+=`<div class="lbl">planner call · ${esc(p.kind)}${p.reason?' · '+esc(p.reason):''} · ${money(p.cost)}</div>`+
      fold('<b>messages it was sent</b>',p.messages.map(m=>`<div class="lbl">${esc(m.role)}</div>${pre(m.text)}`).join(''))+
      (p.transcript?fold('<b>its tool calls and the answers</b>',pre(p.transcript),true):'')+
      (p.rejected&&p.rejected.length?fold(`<b class="res-bad">${p.rejected.length} plan(s) refused by check_plan</b>`,pre(p.rejected)):'')});
    return h+'</div>';
  }
  if(t.reasoning) h+=`<div class="lbl">its words</div><div class="why">${esc(t.reasoning)}</div>`;
  h+=`<div class="lbl">call → result${t.duration_s?` · took ${t.duration_s}s sim, ${t.wall_s}s wall`:''}</div>${pre(callText(t))}${pre(t.result)}`;
  if(t.data&&Object.keys(t.data).length) h+=fold('<b>result data</b>',pre(t.data));
  t.checks.forEach(c=>{h+=`<div class="lbl">done_when check · ${esc(c.step)} · ${c.judge==='grounded'?'code':'LLM judge'}</div>${pre(`${c.condition}\n→ ${c.passed?'PASSED':'NOT YET'}: ${c.reason}${c.judge&&c.judge!=='grounded'?'\njudge: '+c.judge:''}`)}`+fold('the kitchen it was judged on',pre(c.observation||''))});
  if(t.plan_diff&&t.plan_diff.length) h+=`<div class="lbl">plan changes</div>${pre(t.plan_diff.join('\n'))}`;
  const notes=t.edits.filter(e=>!(t.plan_diff||[]).some(d=>d.includes(e.change)));
  if(notes.length) h+=fold(`<b>plan edits and notes</b> (${notes.length})`,pre(notes.map(e=>`${e.step||'plan'}: ${e.change}${e.reason?'  ('+e.reason+')':''}`).join('\n')));
  if(t.events.length) h+=`<div class="lbl">events</div>${pre(t.events)}`;
  if(t.extra_calls&&t.extra_calls.length) h+=fold('<b>extra calls in this turn</b>',pre(t.extra_calls));
  const q=t.request;
  if(q){h+=`<div class="lbl">the LLM call that chose it · ${q.prompt_tokens??'?'} tokens in${q.cached?` (${q.cached} cached)`:''}, ${q.completion_tokens??'?'} out · ${money(q.cost)}</div>`+
    msgView({role:'system',text:R.system||''},{sysNote:'the executor\'s instructions (same every turn, see How it started)'})+
    (q.window.length?fold(`<span class="mute">the last ${q.window.length} messages it also got (its recent turns)</span>`,chat(q.window,{max:600})):'')+
    msgView({role:'user',text:q.state},{label:'user · TASK STATE',max:600})+msgView({role:'assistant',text:q.reply,calls:q.calls})}
  if(t.plan_call){const p=t.plan_call;h+=`<div class="lbl">replan · ${esc(p.reason||'')} · ${money(p.cost_usd)}</div>`+chat(_m(p.messages),{max:1200})}
  return h+'</div>';
}
function drawTraj(){
  const v=($('q').value||'').toLowerCase(),only=$('onlybad').checked;
  $('traj').innerHTML=T.filter(t=>(!only||bad(t)||t.turn===0)&&(!v||[callText(t),t.step,t.reasoning,t.result&&t.result.message,t.checks.map(c=>c.condition).join(' ')].join(' ').toLowerCase().includes(v)))
    .map(t=>t.i===sel?row(t).replace('class="turn"','class="turn sel"').replace(/<\/div>$/,detail(t)+'</div>'):row(t)).join('')||'<p class="mute">No turn matches.</p>';
}
// state panel
function worldView(t){
  const before=t.turn===0?null:(t.world_before||[]),after=t.world||[],diff=t.world_diff||[];
  const added=new Set(diff.filter(d=>d[0]==='+').map(d=>d.slice(2))),removed=diff.filter(d=>d[0]==='-').map(d=>d.slice(2));
  const groups=[['robot',l=>l.startsWith('held:')],['fixtures',l=>/^(burner|fridge|cabinet|toaster|microwave|oven|sink|dishwasher|stove|drawer|faucet)/.test(l)],['cooking',l=>/cook state|stirred|beaten|of heat/.test(l)],['objects',()=>true]];
  const seen=new Set();let h='<div class="wl">';
  groups.forEach(([g,f])=>{const ls=after.filter(l=>!seen.has(l)&&f(l));ls.forEach(l=>seen.add(l));if(!ls.length)return;
    h+=`<div class="grp">${g}</div>`+ls.map(l=>`<div class="${added.has(l)?'add':''}">${added.has(l)?'+ ':''}${esc(l)}</div>`).join('')});
  if(removed.length) h+=`<div class="grp">gone this turn</div>`+removed.map(l=>`<div class="del">${esc(l)}</div>`).join('');
  return h+'</div>'+(diff.length?'':'<p class="mute">Nothing in the kitchen changed this turn.</p>')+'<p class="mute" style="font-size:12px">The true kitchen after this turn, rebuilt from the run log. Green lines changed in this turn. A timer in brackets shows its value when that line last changed.</p>';
}
function planView(t){
  const p=t.plan||[];if(!p.length)return '<p class="mute">No plan yet.</p>';
  return p.map(s=>`<div class="pstep ${s.status==='active'?'active':''}"><span class="mono" style="color:${hue(s.id)}">${esc(s.id)}</span><span>${esc(s.goal)}<div class="mono mute">done when: ${esc(s.done_when||'')}</div>${s.deadline?`<div class="mono res-bad">deadline: ${esc(s.deadline)}</div>`:''}${(s.depends_on||[]).length?`<div class="mute" style="font-size:12px">after ${esc(s.depends_on.join(', '))}</div>`:''}</span><span class="st-${esc(s.status)}" style="font-size:12px;font-weight:600">${esc(s.status)}</span></div>`).join('');
}
function goalView(t){
  const g=t.goal;if(!g)return '<p class="mute">This run\'s job has no success check.</p>';
  const line=(p,m,want)=>{const ok=want?m.length>0:m.length===0;return `<div><span class="pill ${ok?'p-ok':'p-bad'}">${ok?'✓':'✗'}</span><span><code>${esc(p)}</code><div class="mono mute">${m.length?esc(m.join(' · ')):(want?'no line matches yet':'')}</div></span></div>`};
  return `<p>${g.success?'<span class="pill p-ok">would pass now</span>':'<span class="pill p-bad">would fail now</span>'} <span class="mute">the job's success check on the kitchen after t${t.turn} (the agent never sees it)</span></p><div class="goal"><div class="lbl">require</div>${g.require.map(([p,m])=>line(p,m,true)).join('')}<div class="lbl">forbid</div>${g.forbid.map(([p,m])=>line(p,m,false)).join('')}</div>`;
}
function mapView(t){
  const P=R.paths.slice(0,t.paths||0);const all=R.paths.flatMap(p=>p.points);if(!all.length)return '<p class="mute">The robot did not drive in this run.</p>';
  const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]),x0=Math.min(...xs)-.5,x1=Math.max(...xs)+.5,y0=Math.min(...ys)-.5,y1=Math.max(...ys)+.5;
  const W=420,H=Math.max(200,Math.min(420,W*(y1-y0)/(x1-x0||1))),sx=x=>(x-x0)/(x1-x0)*W,sy=y=>H-(y-y0)/(y1-y0)*H;
  let s=`<svg viewBox="-30 -14 ${W+60} ${H+28}" width="100%" role="img" aria-label="robot path">`;
  R.paths.forEach((p,i)=>{const on=i<P.length;s+=`<polyline fill="none" stroke="${on?'var(--acc)':'var(--line)'}" stroke-width="${on&&i===P.length-1?3:1.5}" stroke-linejoin="round" points="${p.points.map(q=>sx(q[0]).toFixed(1)+','+sy(q[1]).toFixed(1)).join(' ')}"/>`;
    const e=p.points[p.points.length-1];s+=`<circle cx="${sx(e[0])}" cy="${sy(e[1])}" r="3" fill="${on?'var(--acc)':'var(--line)'}"/><text x="${sx(e[0])+5}" y="${sy(e[1])-5}">${esc(p.to||'')}</text>`});
  const ps=t.pose;if(ps){const a=(ps.yaw_deg||0)*Math.PI/180,cx=sx(ps.x),cy=sy(ps.y);s+=`<circle cx="${cx}" cy="${cy}" r="7" fill="var(--ok)"/><line x1="${cx}" y1="${cy}" x2="${cx+16*Math.cos(a)}" y2="${cy-16*Math.sin(a)}" stroke="var(--ok)" stroke-width="3"/>`}
  return s+`</svg><p class="mute">${ps?`robot at x ${ps.x}, y ${ps.y}, facing ${ps.yaw_deg}° (last known after t${t.turn})`:'no pose yet'} · ${P.length} of ${R.paths.length} drives so far</p>`;
}
function sawView(t){
  const q=t.request;if(!q)return '<p class="mute">No executor LLM call this turn.</p>';
  return `<p class="mute">The TASK STATE the executor was sent at the start of t${t.turn}: its belief, next to the true kitchen in the Kitchen tab.</p>${pre(q.state)}`;
}
const TABS=[['kitchen','Kitchen'],['saw','What the agent saw'],['plan','Plan'],['map','Map'],['goal','Success check']];
function drawState(){
  const t=T[sel];
  let h='';
  h+=`<div class="box"><h2>State at t${t.turn}${t.t!=null?` <span class="mute" style="font-weight:400">· ${dur(t.t)} sim</span>`:''}</h2><div class="tabs" role="tablist">${TABS.map(([k,l])=>`<button role="tab" data-tab="${k}" class="${tab===k?'on':''}">${l}</button>`).join('')}</div><div id="tabbody">${({kitchen:worldView,saw:sawView,plan:planView,map:mapView,goal:goalView})[tab](t)}</div></div>`;
  if(sel===T.length-1) h+=`<div class="box"><h2>Kitchen at the start and the end</h2><div class="two"><div><div class="lbl">start</div>${pre((R.world_start||[]).join('\n'))}</div><div><div class="lbl">end</div>${pre((R.world_end||[]).join('\n'))}</div></div></div>`;
  const st=$('state');st.innerHTML=h;
  st.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;drawState()});
}
if(R.video){
  $('vbox').innerHTML=`<div class="box"><video id="vid" controls preload="metadata" src="${R.video}"></video><div class="ctl"><label><input type="checkbox" id="follow" checked> video follows the selected turn, and the turn follows the video</label>${R.marks.length?'':'<span class="mute">This run has no video marks (recorded before they existed), so the video is not synced to the turns.</span>'}</div></div>`;
  const v=$('vid');
  v.addEventListener('timeupdate',()=>{if(!follow||v.paused||!R.marks.length)return;let k=null;R.marks.forEach(m=>{if(m.s<=v.currentTime+0.01)k=m.turn});
    if(k!=null&&byN[k]&&byN[k].i!==sel)select(byN[k].i,{fromVideo:true})});
  $('follow').onchange=e=>{follow=e.target.checked};
}
function seekVideo(){
  const v=document.getElementById('vid');if(!v||!follow||!R.marks.length)return;
  const t=T[sel];const m=R.marks.find(m=>m.turn===t.turn)||R.marks.filter(m=>m.turn<=t.turn).pop();
  if(m&&Math.abs(v.currentTime-m.s)>0.05)v.currentTime=m.s;
}
function select(i,o={}){
  sel=Math.max(0,Math.min(T.length-1,i));
  document.querySelectorAll('.cell').forEach(c=>c.classList.toggle('sel',+c.dataset.i===sel));
  drawTraj();drawState();if(!o.fromVideo)seekVideo();
  const pr=$('prelude');if(pr)pr.classList.toggle('sel',sel===0&&T[0].turn===0);
  if(T[sel].turn===0&&!o.noScroll){const pp=$('pre-plan')||pr;if(pp)pp.scrollIntoView({block:'start'})}
  const el=document.querySelector('.turn.sel');if(el&&!o.noScroll)el.scrollIntoView({block:'nearest'});
  try{history.replaceState(null,'','#t'+T[sel].turn)}catch(e){}
}
$('cells').onclick=e=>{const c=e.target.closest('.cell');if(c)select(+c.dataset.i)};
$('traj').onclick=e=>{if(e.target.closest('.detail'))return;const r=e.target.closest('.turn');if(r)select(+r.dataset.i,{noScroll:true})};
$('prev').onclick=()=>select(sel-1);$('next').onclick=()=>select(sel+1);
const nextBad=()=>{const k=T.findIndex((t,i)=>i>sel&&bad(t));if(k>=0)select(k)};$('nextbad').onclick=nextBad;
$('q').oninput=drawTraj;$('onlybad').onchange=drawTraj;
document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
  if(e.key==='ArrowRight'||e.key==='j'){e.preventDefault();select(sel+1)}else if(e.key==='ArrowLeft'||e.key==='k'){e.preventDefault();select(sel-1)}else if(e.key==='f')nextBad()});
const h=(location.hash.match(/^#t(\d+)$/)||[])[1];select(h&&byN[+h]?byN[+h].i:Math.min(1,T.length-1),{noScroll:!h});
</script></body></html>"""

INDEX = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChefBot runs</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>""" + STYLE + r"""
/* layout: a header with filters, a per-task summary, then every run */
main{padding:18px max(16px,env(safe-area-inset-right,0px)) 60px max(16px,env(safe-area-inset-left,0px));max-width:1400px;margin:0 auto}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:4px 0;overflow-x:auto;margin-bottom:16px}
tr.r:hover td{background:var(--soft)}tr.r td:first-child{white-space:nowrap}td a{text-decoration:none}.rate{display:inline-block;height:8px;border-radius:4px;background:var(--ok);vertical-align:middle}
.rate.bg{background:var(--badbg);width:80px;position:relative}.rate.bg>span{position:absolute;inset:0 auto 0 0;background:var(--ok);border-radius:4px}
</style></head><body><main>
<h1>ChefBot runs</h1><p class="mute" id="n"></p>
<div class="bar"><input type="search" id="q" placeholder="filter: task, run, model" aria-label="filter runs"><select id="env" aria-label="environment"><option value="">every env</option><option>symbolic</option><option>robocasa</option></select>
<select id="res" aria-label="result"><option value="">every result</option><option value="ok">success</option><option value="bad">failure</option><option value="none">not judged</option></select></div>
<h2>By task</h2><div class="box"><table id="tasks"></table></div>
<h2>Every run</h2><div class="box"><table id="runs"></table></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>c==null?'':'$'+Number(c).toFixed(2);const dur=s=>s==null?'':`${Math.floor(s/60)}:${String(Math.round(s%60)).padStart(2,'0')}`;
const res=r=>r.success==null?'<span class="pill p-mute">not judged</span>':r.success?'<span class="pill p-ok">success</span>':'<span class="pill p-bad">failure</span>';
function draw(){
  const q=($('q').value||'').toLowerCase(),env=$('env').value,rs=$('res').value;
  const rows=D.filter(r=>(!q||[r.task,r.name,r.model].join(' ').toLowerCase().includes(q))&&(!env||r.env===env)&&(!rs||(rs==='ok'?r.success===true:rs==='bad'?r.success===false:r.success==null)));
  $('n').textContent=`${rows.length} of ${D.length} runs · newest first · click a run to inspect it turn by turn`;
  const by={};rows.forEach(r=>{const k=r.task+' · '+r.env;(by[k]=by[k]||[]).push(r)});
  $('tasks').innerHTML='<tr><th>task · env</th><th class="num">runs</th><th>passed</th><th class="num">median turns</th><th class="num">median cost</th><th>last</th></tr>'+Object.entries(by).sort((a,b)=>b[1].length-a[1].length).map(([k,rs])=>{
    const j=rs.filter(r=>r.success!=null),ok=j.filter(r=>r.success).length,med=a=>{a=a.filter(x=>x!=null).sort((x,y)=>x-y);return a.length?a[Math.floor(a.length/2)]:null};
    return `<tr><td>${esc(k)}</td><td class="num">${rs.length}</td><td>${j.length?`<span class="rate bg"><span style="width:${ok/j.length*100}%"></span></span> ${ok}/${j.length}`:'<span class="mute">not judged</span>'}</td><td class="num">${med(rs.map(r=>r.turns))??''}</td><td class="num">${money(med(rs.map(r=>r.cost)))}</td><td>${res(rs[0])}</td></tr>`}).join('');
  $('runs').innerHTML='<tr><th>run</th><th>task</th><th>env</th><th>result</th><th class="num">turns</th><th class="num">failed</th><th class="num">checks not yet</th><th class="num">sim</th><th class="num">cost</th><th>model</th></tr>'+rows.map(r=>
    `<tr class="r"><td class="mono">${r.view?`<a href="${esc(r.name)}/view.html">${esc(r.date)}</a>`:esc(r.date)}${r.video?' <span class="pill p-acc">video</span>':''}${r.view_error?` <span class="pill p-warn" title="${esc(r.view_error)}">no page</span>`:''}</td><td>${esc(r.task)}<div class="mute" style="font-size:12px">${esc([...(r.missing||[]).map(m=>'missing '+m),...(r.forbidden||[]).map(m=>'forbidden '+m)].join(' · '))}</div></td><td>${esc(r.env)} <span class="mute">s${esc(r.seed)}</span></td><td>${res(r)} <span class="mute">${esc(r.outcome)}</span></td><td class="num">${r.turns??''}</td><td class="num">${r.errors||''}</td><td class="num">${r.check_failures||''}</td><td class="num">${dur(r.sim_s)}</td><td class="num">${money(r.cost)}</td><td class="mono mute">${esc((r.model||'').split('/').pop())}</td></tr>`).join('');
}
const $=id=>document.getElementById(id);['q','env','res'].forEach(id=>$(id).addEventListener('input',draw));draw();
</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="a run folder (runs/<run>) or the runs folder itself")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    ap.add_argument("--no-views", action="store_true", help="with the runs folder: only the index, no run pages")
    a = ap.parse_args(argv)
    p = a.path.resolve()
    out = build(p) if (p / "start.json").exists() else build_index(p, views=not a.no_views)
    print(f"view: {out}")
    if a.open:
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
