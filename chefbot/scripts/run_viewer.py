"""One page per run with three synced panes: the trace, the kitchen map (the agent's belief against the truth) and the
RoboCasa video; and an index page for a folder of runs (a benchmark batch).

    python -m chefbot.scripts.run_viewer runs/<run> --out runs/viewer            # -> runs/viewer/<run>/index.html
    python -m chefbot.scripts.run_viewer runs/<batch> --out runs/viewer/<batch>  # every run in it + index.html
    python -m chefbot.scripts.run_viewer runs/<a> runs/<b> --out runs/viewer     # these runs + index.html

The run page (self-contained: the data, the map's floor and the code are in the html; the video sits next to it):
  trace   each turn's thought, tool call, result, done_when checks, plan changes, events, the TASK STATE the agent
          was sent (its LESSONS block open if there is one) and the planner's conversation (turn 0 and each replan)
  map     top-down: the floor (RoboCasa's occupancy grid), fixtures (burners on in orange, doors open in green), the
          robot with its heading and the path so far, what it holds; true places as dots and the agent's belief as
          rings, a line from belief to truth when they differ, and the list of differences: misplaced, unknown (true,
          not believed), missing (believed, not there), believed gone (the agent gave it up as missing, but it is
          there); each belief with its confidence band (sure / probably / maybe / lost) when the run logged one;
          appliances (power on/off, doors), lids (which lid is on which pot) and food cook states, per turn
  video   seeked to the turn: click a turn and the video jumps; play the video and the trace and the map follow
  a scrubber over the turns, with failed actions, checks and replans marked. A run with no video steps through turns.

The belief after a turn is belief.jsonl when the run logged it (run_agent.py), else the KITCHEN block of the next
turn's TASK STATE (belief_map.py); a run with neither (some scripted runs) shows the truth only, and says so. It only
reads what a run saved; nothing is re-run.

The index has a row per run with what tells runs of one task apart: the folder it sits in (episode2_lessons vs
episode2_none, before vs after), layout and style, library, the bench variant, lessons and memory on or off, the
KITCHEN view, the git commit.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
from pathlib import Path

from chefbot.scripts import belief_map as bm
from chefbot.scripts.run_view import _load, _msgs, load_run

REPO = Path(__file__).resolve().parents[2]


def is_run(d: Path) -> bool:
    return (d / "start.json").exists() and (d / "run.jsonl").exists()


def find_runs(d: Path, depth: int = 3) -> list[Path]:
    """Run folders in d (d itself if it is one), down to `depth` levels."""
    if is_run(d):
        return [d]
    if depth == 0 or not d.is_dir():
        return []
    out = []
    for c in sorted(d.iterdir()):
        if c.is_dir() and c.name not in ("maps", "viewer", "harbor"):
            out += find_runs(c, depth - 1)
    return out


def partial_credit(run: Path, end: dict) -> float | None:
    """A partial score if anything logged one (the bench thread's scorer); None if not."""
    gt = end.get("ground_truth") or {}
    for src in (end, gt, _load(run / "score.json", {}), _load(run / "bench.json", {}), _load(run / "partial.json", {})):
        if not isinstance(src, dict):
            continue
        for k in ("partial_credit", "partial", "credit", "score"):
            v = src.get(k)
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, dict):
                for kk in ("score", "value", "fraction", "credit"):
                    if isinstance(v.get(kk), (int, float)) and not isinstance(v.get(kk), bool):
                        return float(v[kk])
    return None


def _turn_view(t: dict) -> dict:
    q = t.get("request") or {}
    out = {k: t.get(k) for k in ("turn", "t", "step", "reasoning", "tool", "args", "result", "checks", "edits", "events",
                                 "plan", "pose", "world", "world_diff", "duration_s")}
    out["goal_ok"] = (t.get("goal") or {}).get("success")
    out["missing"] = (t.get("goal") or {}).get("missing")
    if q:
        out["request"] = {"state": q.get("state"), "reply": q.get("reply"), "cost": q.get("cost"),
                          "prompt_tokens": q.get("prompt_tokens"), "completion_tokens": q.get("completion_tokens"),
                          "cached": q.get("cached")}
    for c in out.get("checks") or []:
        c.pop("observation", None)
    if t.get("plan_call"):
        pc = t["plan_call"]
        out["plan_call"] = {"kind": pc.get("kind"), "reason": pc.get("reason"), "cost": pc.get("cost_usd"),
                            "messages": _msgs(pc.get("messages")), "plan": pc.get("plan")}
    if t.get("planning"):
        out["planning"] = [{k: c.get(k) for k in ("kind", "reason", "cost", "messages", "transcript", "plan", "questions", "refused")}
                           for c in t["planning"]]
        out["request_text"] = t.get("request_text")
    return out


def run_data(run: Path) -> dict:
    d = load_run(run)
    start, end = _load(run / "start.json", {}), _load(run / "end.json", {})
    log = bm.load_belief_log(run)
    layout = bm.layout_for(run, start, log.get(0) or (log[min(log)] if log else None))
    B = bm.beliefs(run, d["turns"], layout.get("objects"))
    marks = {m["turn"]: m["s"] for m in d.get("marks") or []}
    turns = []
    for t in d["turns"]:
        v = _turn_view(t)
        truth = bm.truth_from_world(t.get("world") or [])
        belief = B.get(t["turn"])
        diff = bm.compare(belief, truth, layout["fixtures"])
        if belief is None:  # nothing to compare with: the truth only, not a disagreement
            for r in diff:
                r["status"] = "nobelief"
        v["truth"] = {k: truth.get(k) for k in ("held", "states", "power", "doors", "lids", "cook")}
        v["belief"] = {k: (belief or {}).get(k) for k in ("held", "fixtures", "source")} if belief else None
        v["diff"] = diff
        v["placed"] = bm.placed(layout, diff, t.get("pose"))
        v["video_s"] = 0.0 if t["turn"] == 0 and marks else marks.get(t["turn"])
        turns.append(v)
    from_state = any("TASK STATE" in ((t.get("belief") or {}).get("source") or "") for t in turns)
    if log:
        belief_note = "belief.jsonl: the agent's own map after each turn, with its confidence"
    elif from_state:
        belief_note = ("no belief.jsonl in this run (scripted, or from before Dec 2026): the belief is read from the "
                       "KITCHEN block of the TASK STATE sent the next turn, without confidences")
    else:
        belief_note = ("no belief recorded in this run (no belief.jsonl and no TASK STATE): the map shows the true "
                       "kitchen only" + (", and the start map as the agent's belief" if layout.get("objects") else ""))
    poses = [t.get("pose") for t in d["turns"]]
    box = bm.bounds(layout, poses, [p["points"] for p in d.get("paths") or []])
    tt = d.get("totals") or {}
    return {"name": d["name"], "task": d.get("task"), "task_file": d.get("task_file"), "env": d.get("env"),
            "seed": d.get("seed"), "models": d.get("models"), "agent": d.get("agent"), "outcome": d.get("outcome"),
            "summary": d.get("summary"), "totals": tt, "ground_truth": d.get("ground_truth"),
            "partial": partial_credit(run, end), "goal_end": d.get("goal_end"), "system": d.get("system"),
            "layout": {"fixtures": layout["fixtures"], "grid": layout.get("grid"), "source": layout["source"]},
            "box": box, "paths": d.get("paths") or [], "marks": d.get("marks") or [], "video": None,
            "belief_logged": bool(log), "belief_note": belief_note,
            "belief_none": not log and not from_state,
            "turns": turns}


def _link_video(src: Path, dst: Path) -> None:
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def page_html(data: dict) -> str:
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    return PAGE.replace("__TITLE__", html.escape(f"{data.get('task') or data['name']} run viewer")).replace("__DATA__", blob)


def build_run(run: Path, out: Path, video_href: str | None = None, index_href: str | None = "../index.html") -> Path:
    """Writes out/index.html for one run (and out/video.mp4, a hard link to the run's video, when there is one).
    video_href: point the page at a video elsewhere instead (to_harbor's agent/recording.mp4)."""
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = run_data(run)
    video = run / "video.mp4"
    if video_href:
        data["video"] = video_href
    elif video.exists():
        _link_video(video, out / "video.mp4")
        data["video"] = "video.mp4"
    data["index"] = index_href
    page = out / "index.html"
    page.write_text(page_html(data))
    return page


def _variant(task: str | None, task_file: str | None) -> str | None:
    """The bench variant: what follows the recipe in the task name (fried_sausage__near -> near; bench/variants.py
    names them recipe__tags), else the job file's bench section, if it has one."""
    if task and "__" in task:
        return task.split("__", 1)[1]
    if task_file:
        bench = (bm._job({"task_file": task_file}) or {}).get("bench")
        if isinstance(bench, dict):
            return ", ".join(f"{k} {v}" for k, v in bench.items() if k not in ("job", "native") and not isinstance(v, (dict, list)))
    return None


def _lessons(start: dict) -> str:
    """'off' when the run had no lessons file, else 'on' with how much the file held when the run began."""
    ls = start.get("lessons")
    if not ls:
        return "off"
    if isinstance(ls, dict):
        keys, runs = ls.get("keys"), ls.get("runs")
        if keys == 0 and not runs:
            return "on (empty)"
        return "on" + (f" ({keys} keys, {runs} runs)" if keys is not None or runs is not None else "")
    return "on"


def _memory(start: dict) -> str:
    m = start.get("memory")
    if not isinstance(m, dict) or not m.get("path"):
        return "off"
    return "loaded" if m.get("loaded") else "new" if not m.get("not_loaded") else "not loaded"


def summary_row(run: Path, root: Path | None = None, prefix: bool = False) -> dict:
    """One index row. root: the folder that was given (the batch); the run's folder relative to it tells runs of
    one task apart (episode2_lessons vs episode2_none, before vs after); prefix: put root's name first (several
    folders were given)."""
    start, end = _load(run / "start.json", {}), _load(run / "end.json", {})
    gt, tt = end.get("ground_truth") or {}, end.get("totals") or {}
    folder = run.parent.name
    if root is not None and run.parent.is_relative_to(root):
        rel = str(run.parent.relative_to(root))
        folder = root.name if rel == "." else rel if not prefix else f"{root.name}/{rel}"
    cfg = start.get("config") if isinstance(start.get("config"), dict) else {}
    layout = start.get("layout")
    if layout is None and start.get("env") == "symbolic":  # the symbolic kitchen's name stands for the layout
        layout = ((bm._job(start).get("symbolic") or {}).get("kitchen")) or "default"
    return {"name": run.name, "task": start.get("task"), "env": start.get("env"), "seed": start.get("seed"),
            "folder": folder, "layout": layout, "style": start.get("style"), "library": start.get("library"),
            "variant": _variant(start.get("task"), start.get("task_file")), "lessons": _lessons(start),
            "memory": _memory(start), "kitchen_view": cfg.get("kitchen_view"), "commit": start.get("git_commit"),
            "model": (start.get("models") or {}).get("agent"), "outcome": end.get("outcome") or "(no end)",
            "success": gt.get("success"), "missing": gt.get("missing"), "partial": partial_credit(run, end),
            "turns": tt.get("turns"), "errors": tt.get("errors"), "check_failures": tt.get("check_failures"),
            "cost": tt.get("cost_usd"), "sim_s": tt.get("sim_s"), "wall_s": tt.get("wall_s"),
            "video": (run / "video.mp4").exists(), "date": run.name[:17]}


def build_index(rows: list[dict], out: Path, title: str = "ChefBot runs") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({"title": title, "rows": rows}, ensure_ascii=False, default=str).replace("</", "<\\/")
    page = out / "index.html"
    page.write_text(INDEX.replace("__TITLE__", html.escape(title)).replace("__DATA__", blob))
    return page


def build(paths: list[Path], out: Path, title: str | None = None) -> Path:
    """Run folders or folders of runs -> out/<run>/index.html each, and out/index.html listing them (when there is
    more than one run, or a batch folder was given). Returns the page to open."""
    runs = []
    for p in paths:
        runs += find_runs(Path(p))
    if not runs:
        raise SystemExit(f"no run folders (start.json + run.jsonl) under {', '.join(map(str, paths))}")
    single = len(runs) == 1 and len(paths) == 1 and is_run(Path(paths[0]))
    if single:  # one run (bench calls this after each run): its page only, the batch's index is left as it is
        return build_run(runs[0], out / runs[0].name, index_href="../index.html" if (out / "index.html").exists() else None)
    rows, used = [], set()
    roots = {}
    for p in paths:
        for r in find_runs(Path(p)):
            roots.setdefault(r, Path(p) if not is_run(Path(p)) else Path(p).parent)
    for r in runs:
        row = summary_row(r, roots.get(r), prefix=len(paths) > 1)
        slug = r.name if r.name not in used else f"{r.parent.name}_{r.name}"  # two batches' runs of one name
        used.add(slug)
        try:
            build_run(r, out / slug)
            row["page"] = f"{slug}/index.html"
        except Exception as exc:  # an old run in an older format: listed, without a page
            row["page_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return build_index(rows, out, title or (Path(paths[0]).name if len(paths) == 1 else "ChefBot runs"))


STYLE = r"""
:root{--bg:#f4f5f3;--panel:#fff;--ink:#1c201d;--mute:#667068;--line:#dfe3de;--soft:#eef1ed;--acc:#2563a8;--accbg:#e3edf8;
--ok:#2c7a47;--okbg:#e2f3e6;--bad:#b3362d;--badbg:#fbe9e7;--warn:#a36d00;--warnbg:#fbf1d9;--llm:#6a4fc9;--llmbg:#efeafd;
--miss:#7a3cc8;--gone:#c8307f;--gonebg:#fbe6f1;--sans:-apple-system,system-ui,"Segoe UI",sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141714;--panel:#1c201d;--ink:#e7ebe6;--mute:#97a197;--line:#2f3530;--soft:#232824;
--acc:#7fb0e8;--accbg:#1d2b3b;--ok:#7dd197;--okbg:#1c3324;--bad:#f2948b;--badbg:#3b2220;--warn:#e6bb5c;--warnbg:#382d14;
--llm:#b3a1f5;--llmbg:#2a2440;--miss:#c39cf5;--gone:#f08cc0;--gonebg:#3a1f2e;color-scheme:dark}}
*{box-sizing:border-box}[hidden]{display:none!important}html,body{margin:0;height:100%}body{background:var(--bg);color:var(--ink);font:13px/1.45 var(--sans)}
a{color:var(--acc)}.mute{color:var(--mute)}.mono{font-family:var(--mono);font-size:12px}
.pill{display:inline-block;font:600 11px var(--sans);padding:2px 8px;border-radius:99px;white-space:nowrap}
.p-ok{background:var(--okbg);color:var(--ok)}.p-bad{background:var(--badbg);color:var(--bad)}.p-warn{background:var(--warnbg);color:var(--warn)}
.p-llm{background:var(--llmbg);color:var(--llm)}.p-mute{background:var(--soft);color:var(--mute)}.p-acc{background:var(--accbg);color:var(--acc)}
pre{font:11.5px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:7px 9px;margin:4px 0;max-height:380px;overflow:auto}
details>summary{cursor:pointer;color:var(--mute)}button{font:12.5px var(--sans);border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:6px;padding:4px 10px;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{background:var(--accbg);border-color:var(--acc);color:var(--acc)}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:11px;letter-spacing:.03em;text-transform:uppercase}.num{text-align:right;font-variant-numeric:tabular-nums}
"""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>""" + STYLE + r"""
body{display:flex;flex-direction:column;height:100vh;overflow:hidden}
header{background:var(--panel);border-bottom:1px solid var(--line);padding:9px 14px}
.hrow{display:flex;gap:10px;align-items:center;flex-wrap:wrap}h1{font-size:17px;margin:0}
.facts{display:flex;gap:14px;flex-wrap:wrap;color:var(--mute);font-size:12px;margin-top:3px}.facts b{color:var(--ink);font-variant-numeric:tabular-nums}
main{flex:1;display:grid;grid-template-columns:minmax(340px,1fr) minmax(0,1.3fr);gap:10px;padding:10px 14px;min-height:0}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:10px;min-height:0;display:flex;flex-direction:column}
.ph{display:flex;gap:8px;align-items:center;padding:7px 10px;border-bottom:1px solid var(--line);font-weight:600;flex-wrap:wrap}
.ph .sp{flex:1}.pb{overflow:auto;padding:6px 8px;min-height:0;flex:1}
.right{display:flex;flex-direction:column;gap:10px;min-height:0}
.right.hasvideo .vpane{flex:0 0 auto}.vpane video{width:100%;max-height:38vh;background:#000;display:block;border-radius:0 0 10px 10px}
.mpane{flex:1}
.mapwrap{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(220px,1fr);gap:10px;min-height:0}
svg.map{width:100%;height:auto;max-height:52vh;display:block;background:var(--soft);border-radius:8px}
svg.map text{font:9.5px var(--sans);fill:var(--mute);paint-order:stroke;stroke:var(--soft);stroke-width:3px}
svg.map text.obj{fill:var(--ink);font-weight:600}
.turn{border:1px solid transparent;border-radius:7px;padding:4px 7px;cursor:pointer;display:grid;grid-template-columns:40px 1fr;gap:6px}
.turn:hover{background:var(--soft)}.turn.sel{border-color:var(--acc);background:var(--accbg)}
.tn{font:600 11px var(--mono);color:var(--mute);padding-top:1px}.call{font:12px var(--mono);word-break:break-word}
.call.bad{color:var(--bad)}.why{color:var(--mute);font-size:12px;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.turn.sel .why{display:block}.det{grid-column:1/-1;cursor:auto}.lbl{font:600 10px var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--mute);margin:8px 0 2px}
.ck{display:flex;gap:6px;align-items:baseline;margin:2px 0}.tags{display:inline-flex;gap:4px;margin-left:4px}
.m{border-left:3px solid var(--line);padding:2px 0 2px 8px;margin:6px 0}.m .who{font:600 10px var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--mute)}
.m.user{border-color:var(--acc)}.m.assistant{border-color:var(--llm)}.m.tool{border-color:var(--ok)}
.lessons{border:1px solid var(--warn);border-radius:6px;background:var(--warnbg);padding:4px 8px;margin:4px 0}
.diff td{font-size:12px;padding:3px 5px}.st{font:600 10.5px var(--sans);text-transform:uppercase;letter-spacing:.04em}
.st-ok{color:var(--ok)}.st-misplaced{color:var(--bad)}.st-unknown{color:var(--warn)}.st-missing{color:var(--miss)}.st-gone{color:var(--gone)}.st-nobelief{color:var(--mute)}
.band{font:600 10px var(--sans);padding:0 5px;border-radius:99px;background:var(--soft);color:var(--mute);margin-left:3px}.band-probably{color:var(--warn)}.band-maybe{color:var(--bad)}.band-lost{background:var(--gonebg);color:var(--gone)}
.note{border:1px solid var(--line);border-radius:6px;background:var(--soft);padding:4px 8px;margin:4px 0;font-size:11.5px;color:var(--mute)}
.legend{display:flex;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--mute);margin:4px 0}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:3px;vertical-align:-1px}
.plan .ps{display:grid;grid-template-columns:28px 1fr auto;gap:6px;padding:2px 4px;border-radius:4px;font-size:12px}.plan .ps.active{background:var(--accbg)}
.s-done{color:var(--ok)}.s-active{color:var(--acc)}.s-failed,.s-blocked{color:var(--bad)}.s-pending,.s-skipped{color:var(--mute)}
footer{background:var(--panel);border-top:1px solid var(--line);padding:6px 14px 8px}
.scrub{display:flex;gap:8px;align-items:center}.scrub input[type=range]{flex:1}
.cells{display:flex;gap:1px;height:12px;margin:3px 0 0 0}.cell{flex:1;min-width:1px;background:var(--soft);border-radius:1px;cursor:pointer}
.cell.fail{background:var(--bad)}.cell.ckok{background:var(--ok)}.cell.ckno{background:var(--warn)}.cell.plan{background:var(--llm)}.cell.sel{outline:2px solid var(--ink)}
.cell.drift{box-shadow:inset 0 -3px 0 var(--miss)}
@media (max-width:1000px){body{height:auto;overflow:auto}main{grid-template-columns:1fr}.mapwrap{grid-template-columns:1fr}}
</style></head><body>
<header><div class="hrow"><h1 id="title"></h1><span id="verdict"></span><span class="mute" id="links"></span></div><div class="facts" id="facts"></div></header>
<main><section class="pane"><div class="ph">Trace<span class="sp"></span><label class="mute" style="font-weight:400"><input type="checkbox" id="onlybad"> problems only</label></div><div class="pb" id="trace"></div></section>
<div class="right" id="right"><section class="pane vpane" id="vpane" hidden><div class="ph">RoboCasa video<span class="sp"></span><span class="mute" id="vtime" style="font-weight:400"></span></div><video id="video" controls preload="metadata" muted playsinline></video></section>
<section class="pane mpane"><div class="ph">Kitchen map <span class="mute" id="mapsub" style="font-weight:400"></span><span class="sp"></span>
<button data-mode="both" class="on">belief + truth</button><button data-mode="belief">belief</button><button data-mode="truth">truth</button></div>
<div class="pb"><div class="mapwrap"><div><div id="map"></div><div class="legend"><span><i style="background:var(--ok)"></i>agrees</span><span><i style="background:var(--bad)"></i>misplaced</span><span><i style="background:var(--warn)"></i>unknown to the agent</span><span><i style="background:var(--miss)"></i>missing (believed, not there)</span><span><i style="background:var(--gone)"></i>believed gone (given up, but there)</span><span>dot = true place, ring = agent's belief</span></div><div id="beliefnote" class="note" hidden></div><div id="mapnote" class="mute" style="font-size:11.5px"></div></div><div id="side"></div></div></div></section></div></main>
<footer><div class="scrub"><button id="play" title="play / pause (space)">play</button><button id="prev" title="previous turn">prev</button><button id="next" title="next turn">next</button>
<input type="range" id="range" min="0" value="0" aria-label="turn"><span class="mono" id="pos" style="min-width:150px"></span></div><div class="cells" id="cells"></div></footer>
<script id="data" type="application/json">__DATA__</script>
<script>
const R=JSON.parse(document.getElementById('data').textContent),T=R.turns,$=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>c==null?'':'$'+Number(c).toFixed(c<0.1?4:2),clock=s=>s==null?'':`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
const pre=s=>`<pre>${esc(typeof s==='string'?s:JSON.stringify(s,null,1))}</pre>`;
const callText=t=>t.tool?`${t.tool}(${t.args&&typeof t.args==='object'?Object.entries(t.args).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', '):''})`:'';
const failed=t=>t.result&&t.result.success===false, ckbad=t=>(t.checks||[]).some(c=>!c.passed), BAD=new Set(['misplaced','unknown','missing','gone']),drift=t=>(t.diff||[]).some(r=>BAD.has(r.status));
let sel=0,mode=R.belief_none?'truth':'both',timer=null;const V=$('video');
const SLABEL={gone:'believed gone',nobelief:'no belief'},slabel=s=>SLABEL[s]||s;
const bandTag=r=>{const m=r.meta||{},b=r.band||m.band,c=m.confidence;return b||c!=null?`<span class="band band-${esc(b||'')}">${esc(b||'')}${c!=null?' '+Number(c).toFixed(2):''}</span>`:''};
// header
const gt=R.ground_truth||{},tt=R.totals||{};
$('title').textContent=R.task||R.name;
$('verdict').innerHTML=(gt.success==null?'<span class="pill p-mute">not judged</span>':gt.success?'<span class="pill p-ok">SUCCESS</span>':'<span class="pill p-bad">FAILURE</span>')+` <span class="pill p-mute">${esc(R.outcome||'')}</span>`+(R.partial!=null?` <span class="pill p-acc">partial ${Math.round(R.partial*100)}%</span>`:'');
$('links').innerHTML=(R.index?`<a href="${esc(R.index)}">all runs</a> · `:'')+`<span class="mono">${esc(R.name)}</span>`;
$('facts').innerHTML=[['env',R.env],['seed',R.seed],['model',(R.models||{}).agent],['turns',tt.turns],['failed actions',tt.errors],['check fails',tt.check_failures],['cost',money(tt.cost_usd)],['sim',clock(tt.sim_s)],['wall',clock(tt.wall_s)],['belief',R.belief_logged?'logged per turn':R.belief_none?'none recorded':'from TASK STATE']].filter(x=>x[1]!=null&&x[1]!=='').map(([k,v])=>`<span>${k} <b>${esc(v)}</b></span>`).join('')+(gt.missing&&gt.missing.length?`<span>missing <b>${esc(gt.missing.join(', '))}</b></span>`:'');
// video
if(R.video){$('vpane').hidden=false;$('right').classList.add('hasvideo');V.src=R.video}
const vt=T.map(t=>t.video_s);
function turnAt(s){let k=0;for(let i=0;i<T.length;i++){if(vt[i]!=null&&vt[i]<=s+1e-3)k=i}return k}
// trace
function msgs(ms){return (ms||[]).map(m=>`<div class="m ${esc(m.role)}"><div class="who">${esc(m.role)}</div>${pre(m.text||'')}${(m.calls||[]).map(c=>`<div class="mono">call ${esc(c.name)}(${esc(typeof c.args==='string'?c.args:JSON.stringify(c.args))})</div>`).join('')}</div>`).join('')}
function planList(p){const st=(p&&p.steps)||p||[];return st.length?`<div class="plan">${st.map(s=>`<div class="ps ${s.status==='active'?'active':''}"><span class="mono">${esc(s.id)}</span><span>${esc(s.goal)}${s.done_when?`<div class="mono mute">done when: ${esc(s.done_when)}</div>`:''}</span><span class="s-${esc(s.status||'pending')}">${esc(s.status||'')}</span></div>`).join('')}</div>`:''}
function stateView(s){if(!s)return'';const m=s.match(/(^|\n)(LESSONS[^\n]*\n(?:[ \t]+[^\n]*\n?)*)/);
  return (m?`<div class="lbl">lessons the agent was given</div><div class="lessons">${pre(m[2])}</div>`:'')+`<details><summary>TASK STATE sent to the agent this turn</summary>${pre(s)}</details>`}
function detail(t){let h='';
  if(t.planning){h+=`<div class="lbl">planner</div>${t.request_text?`<div><b>request:</b> ${esc(t.request_text)}</div>`:''}`+t.planning.map(c=>`<details ${c.kind==='plan'?'open':''}><summary><b>${esc(c.kind||'plan')}</b> ${esc(c.reason||'')} ${money(c.cost)}</summary>${msgs(c.messages)}${c.transcript?pre(c.transcript):''}${c.plan?'<div class="lbl">plan</div>'+planList(c.plan):''}</details>`).join('')}
  if(t.plan_call){const c=t.plan_call;h+=`<div class="lbl">replan</div><div>${esc(c.reason||'')}</div><details><summary>planner conversation ${money(c.cost)}</summary>${msgs(c.messages)}</details>${c.plan?planList(c.plan):''}`}
  if(t.reasoning)h+=`<div class="lbl">thought</div><div style="white-space:pre-wrap">${esc(t.reasoning)}</div>`;
  if(t.tool){const r=t.result||{};h+=`<div class="lbl">tool call</div><div class="mono">${esc(callText(t))}</div><div class="lbl">result</div><div class="${r.success===false?'call bad':''}">${r.success===false?'<b>FAILED</b> '+esc(r.error||'')+': ':''}${esc(r.message||'')}</div>`}
  if((t.checks||[]).length)h+=`<div class="lbl">done_when checks</div>`+t.checks.map(c=>`<div class="ck"><span class="pill ${c.passed?'p-ok':'p-warn'}">${c.passed?'passed':'not yet'}</span><span><b>${esc(c.step)}</b> <span class="mono">${esc(c.condition)}</span> <span class="mute">(${c.judge==='grounded'?'code':'LLM judge'})</span><div class="mute">${esc(c.reason||'')}</div></span></div>`).join('');
  if((t.edits||[]).length)h+=`<div class="lbl">plan changes</div>`+t.edits.map(e=>`<div class="mono">${esc(e.step||'plan')}: ${esc(e.change)}${e.reason?` <span class="mute">(${esc(e.reason)})</span>`:''}</div>`).join('');
  if((t.events||[]).length)h+=`<div class="lbl">events</div>`+t.events.map(e=>`<div class="mono">${esc(typeof e==='string'?e:JSON.stringify(e))}</div>`).join('');
  if((t.world_diff||[]).length)h+=`<div class="lbl">true kitchen changed</div>`+t.world_diff.map(l=>`<div class="mono" style="color:${l[0]==='+'?'var(--ok)':'var(--bad)'}">${esc(l)}</div>`).join('');
  const q=t.request;if(q){h+=stateView(q.state);if(q.reply&&q.reply!==t.reasoning)h+=`<details><summary>executor reply</summary>${pre(q.reply)}</details>`;h+=`<div class="mute" style="font-size:11.5px;margin-top:4px">${q.prompt_tokens??''} prompt tok${q.cached?` (${q.cached} cached)`:''} · ${q.completion_tokens??''} out · ${money(q.cost)}${t.t!=null?' · sim '+clock(t.t):''}</div>`}
  return `<div class="det">${h}</div>`}
function row(t,i){const tags=[];if((t.checks||[]).length)tags.push(ckbad(t)?'<span class="pill p-warn">check</span>':'<span class="pill p-ok">check</span>');
  if(t.plan_call||t.planning)tags.push('<span class="pill p-llm">plan</span>');if(drift(t))tags.push(`<span class="pill p-bad" title="belief differs from truth">map ${t.diff.filter(r=>BAD.has(r.status)).length}</span>`);if((t.diff||[]).some(r=>r.status==='gone'))tags.push('<span class="pill" style="background:var(--gonebg);color:var(--gone)" title="the agent gave up an object that is there">gone</span>');
  const head=t.turn===0?'<b>planning</b>':`<span class="call ${failed(t)?'bad':''}">${esc(callText(t)||'(no action)')}</span>`;
  return `<div class="turn${i===sel?' sel':''}" data-i="${i}" id="row${i}"><span class="tn">t${t.turn}</span><div>${head}<span class="tags">${tags.join('')}</span>${t.reasoning?`<div class="why">${esc(t.reasoning)}</div>`:''}</div>${i===sel?detail(t):''}</div>`}
function renderTrace(){const only=$('onlybad').checked;$('trace').innerHTML=T.map((t,i)=>(!only||i===sel||t.turn===0||failed(t)||ckbad(t)||drift(t)||t.plan_call)?row(t,i):'').join('')}
$('trace').addEventListener('click',e=>{const r=e.target.closest('.turn');if(!r||e.target.closest('.det'))return;go(+r.dataset.i,'trace')});
$('onlybad').onchange=renderTrace;
// map
const B=R.box,FX=R.layout.fixtures,W=640,SC=W/(B[2]-B[0]),H=(B[3]-B[1])*SC,X=x=>((x-B[0])*SC).toFixed(1),Y=y=>((B[3]-y)*SC).toFixed(1);
const COL={ok:'var(--ok)',misplaced:'var(--bad)',unknown:'var(--warn)',missing:'var(--miss)',gone:'var(--gone)',nobelief:'var(--mute)'};
function fixtures(t){const tr=t.truth||{},st=tr.states||{},pw=tr.power||{},dr=tr.doors||{},bf=(t.belief||{}).fixtures||{};let s='';
  for(const [n,f] of Object.entries(FX)){const [x,y]=f.xy,[fx,fy]=f.facing,ax=-fy,ay=fx,on=(pw[n]??st[n])==='on',open=(dr[n]??st[n])==='open',
    tip=`${n}${pw[n]?': power '+pw[n]:''}${dr[n]?', door '+dr[n]:''}${!pw[n]&&!dr[n]&&st[n]?': '+st[n]:''}${bf[n]?' | agent: '+bf[n]:''}`;
    if(n.startsWith('burner')){s+=`<circle cx="${X(x)}" cy="${Y(y)}" r="${(0.085*SC).toFixed(1)}" fill="${on?'#f08c28':'var(--panel)'}" stroke="var(--mute)" stroke-width="1"><title>${esc(tip)}</title></circle>`;continue}
    const hw=f.width/2,d=0.5,P=[[x+ax*hw,y+ay*hw],[x-ax*hw,y-ay*hw],[x-ax*hw-fx*d,y-ay*hw-fy*d],[x+ax*hw-fx*d,y+ay*hw-fy*d]];
    s+=`<polygon points="${P.map(p=>X(p[0])+','+Y(p[1])).join(' ')}" fill="var(--panel)" fill-opacity=".85" stroke="${open?'var(--ok)':on?'#f08c28':'var(--mute)'}" stroke-width="${open||on?2:1}" ${open?'stroke-dasharray="4 3"':''}><title>${esc(tip)}</title></polygon>`;
    s+=`<text x="${X(x-fx*d/2)}" y="${Y(y-fy*d/2)}" text-anchor="middle" dy="3">${esc(n)}</text>`}
  return s}
function drawMap(t,i){let s=`<svg class="map" viewBox="0 0 ${W} ${H.toFixed(0)}" role="img" aria-label="kitchen map at turn ${t.turn}">`;
  const g=R.layout.grid;if(g)s+=`<image href="${g.png}" x="${X(g.x0)}" y="${Y(g.y1)}" width="${((g.x1-g.x0)*SC).toFixed(1)}" height="${((g.y1-g.y0)*SC).toFixed(1)}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
  s+=fixtures(t);
  const upto=R.paths.filter(p=>p.turn<=t.turn);upto.forEach((p,k)=>{s+=`<polyline fill="none" stroke="var(--acc)" stroke-opacity="${k===upto.length-1&&p.turn===t.turn?.9:.25}" stroke-width="${k===upto.length-1&&p.turn===t.turn?3:1.5}" points="${p.points.map(q=>X(q[0])+','+Y(q[1])).join(' ')}"/>`});
  const pos=t.placed||{};const show=r=>mode==='both'||mode==='belief'&&r.belief||mode==='truth'&&r.truth;
  (t.diff||[]).forEach(r=>{const p=pos[r.obj]||{},c=COL[r.status]||'var(--mute)';if(!show(r))return;
    if(mode==='both'&&p.b&&p.t&&(p.b[0]!==p.t[0]||p.b[1]!==p.t[1]))s+=`<line x1="${X(p.b[0])}" y1="${Y(p.b[1])}" x2="${X(p.t[0])}" y2="${Y(p.t[1])}" stroke="${c}" stroke-width="2" stroke-dasharray="5 3"/>`;
    const m=r.meta||{},band=r.band||m.band,tip=`${r.obj}: ${slabel(r.status)}${r.gave_up?' (the agent gave it up as missing)':''} | belief: ${r.belief??'none'}${band?' ('+band+(m.confidence!=null?' '+Number(m.confidence).toFixed(2):'')+')':''} | truth: ${r.truth??'none'}${r.note?' | '+r.note:''}`;
    if(p.t&&mode!=='belief')s+=`<circle cx="${X(p.t[0])}" cy="${Y(p.t[1])}" r="5.5" fill="${c}"><title>${esc(tip)}</title></circle>`;
    if(p.b&&mode!=='truth'){const conf=typeof m.confidence==='number'?Math.max(m.confidence,r.gave_up?1:0):1,bx=+X(p.b[0]),by=+Y(p.b[1]);s+=`<circle cx="${bx}" cy="${by}" r="9" fill="none" stroke="${c}" stroke-width="2" stroke-opacity="${0.35+0.65*conf}" ${r.status==='missing'||r.gave_up?'stroke-dasharray="3 2"':''}><title>${esc(tip)}</title></circle>`;
      if(r.gave_up)s+=`<path d="M${bx-6} ${by-6}L${bx+6} ${by+6}M${bx-6} ${by+6}L${bx+6} ${by-6}" stroke="${c}" stroke-width="2"><title>${esc(tip)}</title></path>`}
    const L=(mode!=='belief'&&p.t)||p.b;if(L){const lx=(+X(L[0])+4).toFixed(1),ly=(+Y(L[1])-8).toFixed(1);s+=`<text class="obj" x="${lx}" y="${ly}" transform="rotate(-38 ${lx} ${ly})">${esc(r.obj)}${r.status==='missing'?' ?':r.gave_up?' (given up)':''}</text>`}});
  const ps=t.pose;if(ps){const a=(ps.yaw_deg||0)*Math.PI/180,cx=+X(ps.x),cy=+Y(ps.y);s+=`<circle cx="${cx}" cy="${cy}" r="11" fill="var(--acc)" fill-opacity=".9"/><line x1="${cx}" y1="${cy}" x2="${(cx+22*Math.cos(a)).toFixed(1)}" y2="${(cy-22*Math.sin(a)).toFixed(1)}" stroke="var(--acc)" stroke-width="4" stroke-linecap="round"/><text x="${cx}" y="${cy+26}" text-anchor="middle" class="obj">robot${t.truth&&t.truth.held?' holding '+esc(t.truth.held):''}</text>`}
  return s+'</svg>'}
function appliances(t){const tr=t.truth||{},pw=tr.power||{},dr=tr.doors||{},lids=tr.lids||{},cook=tr.cook||{},bf=(t.belief||{}).fixtures||{},bw=Object.assign({},...((t.diff||[]).map(r=>({[r.obj]:r.belief}))));let h='';
  const names=[...new Set([...Object.keys(pw),...Object.keys(dr)])].filter(n=>!n.startsWith('burner')||pw[n]==='on'||bf[n]);
  const burnersOff=Object.keys(pw).filter(n=>n.startsWith('burner')&&pw[n]!=='on'&&!bf[n]);
  if(names.length){h+=`<div class="lbl">appliances and doors (true now)</div><table class="diff"><tr><th></th><th>power</th><th>door</th><th>agent's note</th></tr>`+names.sort().map(n=>`<tr><td><b>${esc(n)}</b></td><td>${pw[n]?`<span class="pill ${pw[n]==='on'?'p-warn':'p-mute'}">${esc(pw[n])}</span>`:''}</td><td>${dr[n]?`<span class="pill ${dr[n]==='open'?'p-ok':'p-mute'}">${esc(dr[n])}</span>`:''}</td><td class="mono mute">${esc(bf[n]||'')}</td></tr>`).join('')+'</table>'+(burnersOff.length?`<div class="mute" style="font-size:11.5px">off: ${esc(burnersOff.join(', '))}</div>`:'')}
  const pots=Object.keys(lids);if(pots.length){h+=`<div class="lbl">lids</div><table class="diff"><tr><th>pot</th><th>true</th><th>agent believes</th></tr>`+pots.sort().map(n=>{const bl=Object.keys(bw).filter(o=>bw[o]===n&&/lid/.test(o));const bad=t.belief&&(bl.length?!bl.includes(lids[n]):!!lids[n]);return `<tr><td><b>${esc(n)}</b></td><td>${lids[n]?`<span class="pill p-acc">covered by ${esc(lids[n])}</span>`:'<span class="pill p-mute">uncovered</span>'}</td><td class="mono"${bad?' style="color:var(--bad)"':''}>${t.belief?esc(bl.length?'covered by '+bl.join(', '):'uncovered')+(bad?' (differs)':''):'<span class="mute">no belief</span>'}</td></tr>`}).join('')+'</table>'}
  const foods=Object.keys(cook);if(foods.length)h+=`<div class="lbl">cook state (true)</div><div class="mono" style="font-size:12px">${foods.sort().map(f=>`${esc(f)}: <b>${esc(cook[f])}</b>`).join(', ')}</div>`;
  return h}
function side(t){const D=t.diff||[],bad=D.filter(r=>BAD.has(r.status)),ok=D.filter(r=>!BAD.has(r.status));
  const rowh=r=>`<tr${r.status==='gone'?' style="background:var(--gonebg)"':''}><td><b>${esc(r.obj)}</b></td><td class="st st-${r.status}" title="${r.status==='gone'?'the agent gave it up as missing (looked where the map has it, did not find it); it is there':''}">${esc(slabel(r.status))}</td><td class="mono">${r.gave_up?'<b>gone</b> <span class="mute">(map: '+esc(r.belief??'?')+')</span>':esc(r.belief??'none')}${bandTag(r)}${r.meta&&r.meta.last_seen!=null?` <span class="mute">seen ${esc(typeof r.meta.last_seen==='number'?clock(r.meta.last_seen):r.meta.last_seen)}</span>`:''}${r.meta&&r.meta.misses?` <span class="mute">${esc(r.meta.misses)} miss${r.meta.misses>1?'es':''}</span>`:''}</td><td class="mono">${esc(r.truth??'none')}</td></tr>`;
  let h=`<div class="lbl">belief vs truth after t${t.turn}</div>`+(!t.belief?'<span class="pill p-mute">no belief recorded: the true kitchen only</span>':bad.length?`<span class="pill p-bad">${bad.length} differ</span>`+(D.some(r=>r.status==='gone')?' <span class="pill" style="background:var(--gonebg);color:var(--gone)">'+D.filter(r=>r.status==='gone').length+' believed gone</span>':''):'<span class="pill p-ok">belief matches the kitchen</span>');
  h+=`<table class="diff"><tr><th>object</th><th></th><th>agent believes</th><th>true</th></tr>${bad.map(rowh).join('')}${ok.map(rowh).join('')}</table>`;
  const bh=(t.belief||{}).held,th=(t.truth||{}).held;h+=`<div class="mute" style="font-size:12px;margin-top:4px">holding: agent ${esc(bh||'nothing')}, truly ${esc(th||'nothing')}${(bh||null)!==(th||null)?' <b style="color:var(--bad)">differs</b>':''}</div>`;
  const ap=appliances(t);if(ap)h+=ap;else{const st=(t.truth||{}).states||{},hot=Object.entries(st).filter(([k,v])=>v==='on'||v==='open');if(hot.length)h+=`<div class="mute" style="font-size:12px">true: ${esc(hot.map(([k,v])=>k+' '+v).join(', '))}</div>`}
  const off=D.filter(r=>{const p=(t.placed||{})[r.obj]||{};return (r.truth&&!p.t)||(r.belief&&!p.b)});if(off.length)h+=`<div class="mute" style="font-size:12px">not drawn (place not on the map): ${esc(off.map(r=>r.obj+' ('+(r.truth||r.belief)+')').join(', '))}</div>`;
  if(t.goal_ok!=null)h+=`<div class="lbl">success check now</div>${t.goal_ok?'<span class="pill p-ok">would pass</span>':'<span class="pill p-mute">would fail</span>'}${(t.missing||[]).length?` <span class="mute mono">missing ${esc(t.missing.join(', '))}</span>`:''}`;
  h+=`<div class="lbl">plan</div>${planList(t.plan)||'<span class="mute">no plan yet</span>'}`;
  return h}
function renderMap(){const t=T[sel];$('map').innerHTML=drawMap(t,sel);$('side').innerHTML=side(t);
  $('mapsub').textContent=`after t${t.turn}`;$('mapnote').textContent=`belief: ${(t.belief||{}).source||'none'} · layout: ${R.layout.source}`;
  const bn=$('beliefnote');bn.hidden=!!R.belief_logged||!R.belief_note;bn.textContent=R.belief_note||''}
// scrubber
const rng=$('range');rng.max=T.length-1;
$('cells').innerHTML=T.map((t,i)=>`<div class="cell ${failed(t)?'fail':(t.plan_call||t.planning)?'plan':(t.checks||[]).length?(ckbad(t)?'ckno':'ckok'):''} ${drift(t)?'drift':''}" data-i="${i}" title="t${t.turn} ${esc(callText(t))}"></div>`).join('');
$('cells').onclick=e=>{const c=e.target.closest('.cell');if(c)go(+c.dataset.i,'scrub')};
rng.oninput=()=>go(+rng.value,'scrub');
function go(i,from){i=Math.max(0,Math.min(T.length-1,i));const changed=i!==sel;sel=i;rng.value=i;
  document.querySelectorAll('.cell.sel').forEach(c=>c.classList.remove('sel'));const c=$('cells').children[i];if(c)c.classList.add('sel');
  if(changed||from==='init'){renderTrace();renderMap();const r=$('row'+i);if(r&&from!=='trace')r.scrollIntoView({block:'nearest'})}
  if(R.video&&from!=='video'&&T[i].video_s!=null){V.currentTime=T[i].video_s+0.02}
  $('pos').textContent=`t${T[i].turn} (${i+1}/${T.length})`+(T[i].video_s!=null?` · video ${clock(T[i].video_s)}`:'')}
V.addEventListener('timeupdate',()=>{$('vtime').textContent=clock(V.currentTime)+(V.duration?' / '+clock(V.duration):'');if(!V.seeking){const k=turnAt(V.currentTime);if(k!==sel)go(k,'video')}});
V.addEventListener('play',()=>$('play').textContent='pause');V.addEventListener('pause',()=>$('play').textContent='play');
function toggle(){if(R.video){V.paused?V.play():V.pause();return}
  if(timer){clearInterval(timer);timer=null;$('play').textContent='play'}else{$('play').textContent='pause';timer=setInterval(()=>{if(sel>=T.length-1){toggle();return}go(sel+1,'play')},800)}}
$('play').onclick=toggle;$('prev').onclick=()=>go(sel-1,'key');$('next').onclick=()=>go(sel+1,'key');
document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('on',x.dataset.mode===mode));
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('on',x===b));renderMap()});
document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA/.test(e.target.tagName)&&e.target.type!=='range')return;if(e.key==='ArrowRight'||e.key==='j'){go(sel+1,'key');e.preventDefault()}else if(e.key==='ArrowLeft'||e.key==='k'){go(sel-1,'key');e.preventDefault()}else if(e.key===' '){toggle();e.preventDefault()}});
const h0=+(location.hash.match(/t(\d+)/)||[])[1];go(Number.isFinite(h0)?Math.max(0,T.findIndex(t=>t.turn===h0)):0,'init');
</script></body></html>"""

INDEX = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>""" + STYLE + r"""
body{padding:16px 20px}h1{font-size:19px;margin:0 0 4px}.sum{display:flex;gap:18px;flex-wrap:wrap;color:var(--mute);margin:6px 0 12px}.sum b{color:var(--ink);font-size:15px}
.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:6px 10px;overflow:auto}th{cursor:pointer;user-select:none}
tr:hover td{background:var(--soft)}input{font:13px var(--sans);padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
.bar{display:inline-block;height:6px;border-radius:3px;background:var(--acc);vertical-align:middle;margin-right:4px}
</style></head><body><h1 id="title"></h1><div class="sum" id="sum"></div>
<div style="margin-bottom:8px"><input type="search" id="q" placeholder="filter: task, folder, variant, lessons, outcome" aria-label="filter runs"></div>
<div class="box"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),rows=D.rows,$=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const clock=s=>s==null?'':`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
$('title').textContent=D.title;
const judged=rows.filter(r=>r.success!=null),wins=judged.filter(r=>r.success).length,parts=rows.filter(r=>r.partial!=null),cost=rows.reduce((a,r)=>a+(r.cost||0),0);
$('sum').innerHTML=`<span>runs <b>${rows.length}</b></span><span>success <b>${wins}/${judged.length}</b>${judged.length?` (${Math.round(100*wins/judged.length)}%)`:''}</span>`+(parts.length?`<span>mean partial credit <b>${Math.round(100*parts.reduce((a,r)=>a+r.partial,0)/parts.length)}%</b></span>`:'')+`<span>total cost <b>$${cost.toFixed(2)}</b></span><span>with video <b>${rows.filter(r=>r.video).length}</b></span>`;
const ALL=[['date','date'],['task','task'],['folder','folder'],['variant','variant'],['env','env'],['layout','layout'],['style','style'],['library','library'],['lessons','lessons'],['memory','memory'],['kitchen_view','kitchen view'],['commit','commit'],['seed','seed'],['outcome','outcome'],['success','result'],['partial','partial'],['turns','turns'],['errors','failed acts'],['check_failures','check fails'],['cost','cost'],['sim_s','sim'],['video','video']];
// a column nobody filled is left out; one that is the same for every run stays (it says what the batch was)
const COLS=ALL.filter(([k])=>['date','task','outcome','success'].includes(k)||rows.some(r=>r[k]!=null&&r[k]!==''&&r[k]!==false&&!(k==='memory'&&r[k]==='off')));
let key='date',dir=-1;
function cell(r,k){const v=r[k];
  if(k==='task')return r.page?`<a href="${esc(r.page)}">${esc(v||r.name)}</a>`:`${esc(v||r.name)} <span class="mute" title="${esc(r.page_error||'')}">(no page)</span>`;
  if(k==='success')return v==null?'<span class="pill p-mute">not judged</span>':v?'<span class="pill p-ok">success</span>':'<span class="pill p-bad">failure</span>'+(r.missing&&r.missing.length?`<div class="mute mono" style="font-size:11px">missing ${esc(r.missing.join(', '))}</div>`:'');
  if(k==='partial')return v==null?'':`<span class="bar" style="width:${Math.round(40*v)}px"></span>${Math.round(100*v)}%`;
  if(k==='cost')return v==null?'':'$'+Number(v).toFixed(3);if(k==='sim_s')return clock(v);if(k==='video')return v?'yes':'';
  if(k==='date'||k==='commit')return `<span class="mono">${esc(v)}</span>`;
  if(k==='lessons')return v&&v!=='off'?`<span class="pill p-warn">${esc(v)}</span>`:`<span class="mute">${esc(v||'')}</span>`;
  if(k==='folder'||k==='variant')return v?`<b>${esc(v)}</b>`:'';return esc(v)}
function render(){$('head').innerHTML=COLS.map(([k,l])=>`<th data-k="${k}" class="${['turns','errors','check_failures','cost','sim_s','partial','seed'].includes(k)?'num':''}">${l}${k===key?(dir>0?' ^':' v'):''}</th>`).join('');
  const q=($('q').value||'').toLowerCase();const rs=rows.filter(r=>!q||[r.task,r.env,r.outcome,r.name,r.folder,r.variant,r.library,r.lessons,r.memory,r.kitchen_view,r.commit,'layout'+r.layout].join(' ').toLowerCase().includes(q)).sort((a,b)=>{const x=a[key],y=b[key];return (x==null)-(y==null)||(x>y?1:x<y?-1:0)*dir});
  $('rows').innerHTML=rs.map(r=>`<tr>${COLS.map(([k])=>`<td class="${['turns','errors','check_failures','cost','sim_s','partial','seed'].includes(k)?'num':''}">${cell(r,k)}</td>`).join('')}</tr>`).join('')}
$('head').onclick=e=>{const th=e.target.closest('th');if(!th)return;const k=th.dataset.k;dir=k===key?-dir:-1;key=k;render()};$('q').oninput=render;render();
</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="+", help="run folders, or folders of runs (a batch)")
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "viewer", help="where the pages go (default runs/viewer)")
    ap.add_argument("--title", help="the index page's title")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    a = ap.parse_args(argv)
    page = build([p.resolve() for p in a.paths], a.out.resolve(), a.title)
    print(f"viewer: {page}")
    if a.open:
        import webbrowser

        webbrowser.open(page.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
