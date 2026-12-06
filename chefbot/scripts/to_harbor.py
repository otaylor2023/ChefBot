"""Write a ChefBot run as a Harbor job, so `harbor view` (assignment2-harness/.venv/bin/harbor) can browse it.

    python -m chefbot.scripts.to_harbor runs/<run>                      # -> runs/harbor/<run>/<trial>/...
    python -m chefbot.scripts.to_harbor runs/<run> --out some/jobs/dir
    <assignment2-harness>/.venv/bin/harbor view runs/harbor             # then open the trial

The layout is Harbor's (0.18):
  <jobs>/<job>/config.json, result.json                    the job
  <jobs>/<job>/<trial>/config.json, result.json, trial.log the trial: outcome, tokens, cost, timing
  <trial>/agent/trajectory.json                            ATIF-v1.7: one step per message, in order
  <trial>/agent/recording.mp4                              the sim video (Harbor's "recording")
  <trial>/agent/frames/tNNN.jpg                            the video frame at the end of turn N (in its observation)
  <trial>/agent/maps/tNNN.jpg                              the kitchen map after turn N: belief vs truth (belief_map.py)
  <trial>/artifacts/viewer.html                            run_viewer.py's page: trace, map and video in sync
  <trial>/verifier/reward.txt, test-stdout.txt, reward.json   the job's success check on the final kitchen
  <trial>/artifacts/kitchen_start.txt, kitchen_end.txt, plan_end.json

The trajectory, in order: what the user asked for; each stage that found and prepared the recipe (its system prompt,
the message it was sent, its reply, and the code checks between them); the planner's conversation; the executor's
system prompt and the request; then one agent step per robot turn. A turn's step has the executor's words, its tool
call, and an observation with the result, the done_when checks, the plan changes, the true kitchen after the turn
(changed lines marked) and the video frame. Each step's `extra` has the structured state (kitchen, TASK STATE the
agent was sent, plan, pose, success check) for viewers that read it (run_view.py's page does).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from chefbot.scripts.run_view import load_run
from chefbot.scripts.trace_view import code_steps

REPO = Path(__file__).resolve().parents[2]
AGENT = "chefbot"


def _when(name: str) -> datetime:
    try:
        return datetime.strptime(name[:17], "%Y-%m-%d_%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime(2026, 1, 1, tzinfo=timezone.utc)


def _iso(t: datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def _args(a) -> dict:
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a) if isinstance(a, str) else {}
        return v if isinstance(v, dict) else {"value": v}
    except ValueError:
        return {"raw": a}


def kitchen_text(world: list[str], diff: list[str]) -> str:
    added = {d[2:] for d in diff if d.startswith("+ ")}
    gone = [d[2:] for d in diff if d.startswith("- ")]
    lines = [("+ " if w in added else "  ") + w for w in world]
    return "\n".join(lines + ["- " + g for g in gone])


def _goal_text(g: dict | None) -> str:
    if not g:
        return "no success check in this job"
    out = [f"success check now: {'WOULD PASS' if g['success'] else 'would fail'}"]
    out += [f"  require {'ok ' if m else 'NO '} {p}" + (f"   <- {'; '.join(m)}" if m else "") for p, m in g["require"]]
    out += [f"  forbid  {'BAD' if m else 'ok '} {p}" + (f"   <- {'; '.join(m)}" if m else "") for p, m in g["forbid"]]
    return "\n".join(out)


class Steps:
    def __init__(self, t0: datetime):
        self.steps: list[dict] = []
        self.t = t0

    def add(self, source: str, message, at: datetime | None = None, **kw) -> dict:
        if at is not None:
            self.t = max(self.t, at)
        s = {"step_id": len(self.steps) + 1, "timestamp": _iso(self.t), "source": source, "message": message or ""}
        s.update({k: v for k, v in kw.items() if v is not None})
        self.steps.append(s)
        return s

    def later(self, seconds) -> None:
        self.t += timedelta(seconds=float(seconds or 0))


def _metrics(prompt=None, completion=None, cached=None, cost=None) -> dict | None:
    m = {"prompt_tokens": prompt, "completion_tokens": completion, "cached_tokens": cached, "cost_usd": cost}
    m = {k: v for k, v in m.items() if v is not None}
    return m or None


def _llm_stage(S: Steps, s: dict, name: str, tool: str, args: dict, observation: str) -> None:
    """A preparation stage that is one LLM call: its system prompt, the message it got, then its reply as a tool
    call (the stage) whose observation is what came out of it (after the code's checks)."""
    msgs = s.get("messages") or []
    for m in msgs:
        if m["role"] in ("system", "user"):
            S.add(m["role"], m["text"], extra={"stage": name})
    usage = (s.get("extra") or {}).get("web searches")
    S.add("agent", f"[{name}] " + (s.get("say") or ""), model_name=s.get("model"),
          tool_calls=[{"tool_call_id": f"call_{s['id']}", "function_name": tool, "arguments": args}],
          observation={"results": [{"source_call_id": f"call_{s['id']}", "content": observation}]},
          metrics=_metrics(cost=s.get("cost")), extra={"stage": name, "reply": s.get("reply"), "web_search": usage,
                                                         "latency_s": s.get("latency")})
    S.later(s.get("latency"))


def _code_stage(S: Steps, sid: str, name: str, tool: str, args: dict, observation: str, say: str, extra=None) -> None:
    S.add("agent", f"[{name}] {say}", tool_calls=[{"tool_call_id": f"call_{sid}", "function_name": tool, "arguments": args}],
          observation={"results": [{"source_call_id": f"call_{sid}", "content": observation}]},
          extra={"stage": name, "code": True, **(extra or {})})


def _parse(text):
    try:
        return json.loads(text) if isinstance(text, str) else text
    except ValueError:
        return None


def preparation(S: Steps, origin: dict | None) -> None:
    if not origin:
        return
    typed = origin.get("typed") or origin.get("dish")
    if typed:
        S.add("user", typed, extra={"stage": "request"})
    for s in origin.get("stages") or []:
        sid = s["id"]
        if sid == "search":
            p = _parse(s.get("reply")) or {}
            c = p.get("candidates") or []
            s["say"] = f"{len(c)} recipe pages for {p.get('dish') or typed!r}"
            _llm_stage(S, s, "recipe search", "web_search", {"dish": p.get("dish") or typed, "max_results": 8},
                       "\n".join(f"{i}. {x.get('site', '')}  {x.get('url')}\n   {x.get('why', '')}" for i, x in enumerate(c)))
        elif sid == "pages":
            ch = s.get("chosen") or {}
            rows = [f"{'KEPT' if c.get('kept') else 'no  '}  {c.get('url')}\n      {c.get('reason')}"
                    f"{'  (%s ingredients, %s steps)' % (c.get('n_ingredients'), c.get('n_steps')) if c.get('kept') else ''}"
                    for c in s.get("table") or []]
            _code_stage(S, sid, "find.py", "check_pages", {"urls": [c.get("url") for c in s.get("table") or []]},
                        "\n".join(rows) + f"\n\nCHOSEN: {ch.get('title')}  {ch.get('url')}  (from its {ch.get('source')} recipe data,"
                        f" serves {ch.get('recipeYield')}, {ch.get('totalTime')})",
                        f"opened each page; chose {ch.get('url')}", {"chosen": ch, "what": s.get("what")})
        elif sid == "translate":
            c = s.get("check") or {}
            s["say"] = "the recipe in English"
            _llm_stage(S, s, "translate", "translate", {"to": "English"},
                       (s.get("reply") or "") + f"\n\ncode check: {c.get('what')}: {'passed' if c.get('passed') else 'FAILED'}")
        elif sid.startswith("extract") and sid != "extract_check":
            s["say"] = "the recipe as structured steps (Jack's extractor)" + (" - " + s["note"] if s.get("note") else "")
            _llm_stage(S, s, "extract", "extract_recipe", {}, s.get("reply") or s.get("error") or "")
        elif sid == "extract_check":
            sm = s.get("summary") or {}
            _code_stage(S, sid, "recipe_ir checker", "check_recipe", {},
                        f"status: {sm.get('status')}\n" + "\n".join(f"{x['id']:>4} {x['verb']:<10} {x.get('quote') or '(' + str(x.get('prov')) + ')'}"
                                                              for x in s.get("recipe_steps") or [])
                        + "".join(f"\nopen: {u.get('step')}: {u.get('message')}" for u in sm.get("unresolved") or []),
                        f"checked the extracted recipe: {sm.get('status')}")
        elif sid == "map":
            c = s.get("check") or {}
            s["say"] = "the recipe's ingredients and tools in this kitchen"
            _llm_stage(S, s, "kitchen map", "map_to_kitchen", {},
                       "\n".join(f"{i['recipe']:<28} -> {i.get('kind') or 'left out'}{' (not served)' if i.get('served') is False else ''}   {i.get('why', '')}"
                                 for i in c.get("items") or [])
                       + ("\nrefused by code: " + "; ".join(f"{r['recipe']} ({r['problem']})" for r in c["refused"]) if c.get("refused") else ""))
    j = origin.get("job")
    if j:
        sc = j.get("success") or {}
        alt = sc["any_of"][0] if "any_of" in sc else sc
        _code_stage(S, "job", "web_job.py", "write_job", {"file": j.get("file")},
                    f"kitchen objects: {', '.join(o.get('name') or o.get('category') for o in j.get('objects') or [])}\n"
                    f"success check (never shown to the agents):\n  require: {alt.get('require')}\n  forbid: {alt.get('forbid')}\n\n"
                    f"request for the planner:\n{j.get('prompt')}", f"wrote {j.get('file')}", {"job": j})


def plan_text(plan: dict | None) -> str:
    if not plan:
        return ""
    out = [f"goal: {plan.get('goal')}"]
    for s in plan.get("steps") or []:
        out.append(f"{s['id']}. {s.get('goal')}\n    done when: {s.get('done_when')}"
                   + (f"\n    after: {', '.join(s['depends_on'])}" if s.get("depends_on") else "")
                   + (f"\n    deadline: {s['deadline']}" if s.get("deadline") else "")
                   + (f"\n    hint: {s['hint']}" if s.get("hint") else ""))
    return "\n".join(out)


def planner_call(S: Steps, call: dict, model: str | None, first: bool) -> None:
    msgs = call.get("messages") or []
    for i, m in enumerate(msgs):
        role, text = m.get("role"), m.get("text") or ""
        if role == "system" and first:
            S.add("system", text, extra={"stage": "planner"})
        elif role == "user" and (first or i > 1):
            S.add("user", text, extra={"stage": "planner"})
        elif role == "assistant":
            calls = m.get("calls") or []
            ids = [f"call_plan{call.get('turn') or 0}_{i}_{k}" for k in range(len(calls))]
            nxt = [x for x in msgs[i + 1:i + 1 + len(calls)] if x.get("role") == "tool"]
            results = []
            for k, (cid, c) in enumerate(zip(ids, calls)):
                body = nxt[k]["text"] if k < len(nxt) else ""
                if c["name"] == "submit_plan" and body.strip().startswith("Accepted"):
                    body += "\n\n" + plan_text(_args(c.get("args")))
                results.append({"source_call_id": cid, "content": body})
            S.add("agent", "[planner] " + (m.get("text") or ""), model_name=model,
                  tool_calls=[{"tool_call_id": cid, "function_name": c["name"], "arguments": _args(c.get("args"))}
                              for cid, c in zip(ids, calls)] or None,
                  observation={"results": results} if results else None,
                  metrics=_metrics(cost=call.get("cost") if m is [x for x in msgs if x.get("role") == "assistant"][-1] else None),
                  extra={"stage": "planner", "kind": call.get("kind"), "reason": call.get("reason")})
    for r in call.get("rejected") or []:
        S.steps[-1].setdefault("extra", {}).setdefault("rejected_plans", []).append(r)


def _number_plan(S: Steps, n: int | None) -> None:
    """Marks the last planner step with which planner call it was (0: the plan, 1...: the replans, as codemap.py
    counts Planner.plan and Planner.replan)."""
    S.plan_n = getattr(S, "plan_n", -1) + 1 if n is None else n
    for s in reversed(S.steps):
        if s["source"] == "agent" and (s.get("extra") or {}).get("stage") == "planner":
            s["extra"]["plan_n"] = S.plan_n
            return


def frames(video: Path, marks: list[dict], out: Path, end_s: float | None) -> dict[int, str]:
    """One jpg per turn: the video at the end of that turn (just before the next turn's mark)."""
    if not video.exists() or not marks or not shutil.which("ffmpeg"):
        return {}
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for i, m in enumerate(marks):
        at = (marks[i + 1]["s"] if i + 1 < len(marks) else (end_s or m["s"] + 1)) - 0.06
        f = out / f"t{m['turn']:03d}.jpg"
        if not f.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, at):.2f}", "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=880:-2", "-q:v", "5", str(f)], check=False)
        if f.exists():
            got[m["turn"]] = f"frames/{f.name}"
    return got


def map_text(v: dict) -> str:
    """The map's verdict on one turn: where the agent's belief and the true kitchen differ."""
    if not v.get("belief"):
        return f"kitchen map after t{v['turn']}: the agent's belief was not recorded (no belief.jsonl, no KITCHEN block), the true kitchen only"
    bad = [r for r in v.get("diff") or [] if r["status"] not in ("ok", "nobelief")]
    head = f"kitchen map after t{v['turn']}, the agent's belief ({(v.get('belief') or {}).get('source') or 'none'}) vs the truth: "
    if not bad:
        return head + "they agree"

    def believes(r: dict) -> str:
        band = f", {r['band']}" if r.get("band") else ""
        if r["status"] == "gone":
            return f"gave it up as missing (map said {r['belief'] or '?'}{band})"
        return f"believes {r['belief'] or 'nothing'}{band}"

    return head + f"{len(bad)} differ\n" + "\n".join(f"  {r['obj']}: {'believed gone' if r['status'] == 'gone' else r['status']}"
                                                    f" ({believes(r)}, truly {r['truth'] or 'not there'})" for r in bad)


def maps(run: Path, out: Path) -> tuple[dict, dict[int, dict]]:
    """run_viewer's data for the run, and per turn its map (belief vs truth) with a jpg of it in out/."""
    from chefbot.scripts.belief_map import render_png
    from chefbot.scripts.run_viewer import run_data

    data = run_data(run)
    got = {}
    for v in data["turns"]:
        f = out / f"t{v['turn']:03d}.jpg"
        try:
            ok = render_png(data["layout"], data["box"], v, f)
        except Exception:  # a map image is a nicety: the text and extra.map still say it
            ok = None
        got[v["turn"]] = {"view": v, "img": f"maps/{f.name}" if ok else None}
    return data, got


def executor(S: Steps, d: dict, t_run: datetime, imgs: dict[int, str], model: str | None, mapped: dict | None = None) -> None:
    if d.get("system"):
        S.add("system", d["system"], extra={"stage": "executor", "tools": d.get("tools")})
    marks = {m["turn"]: m["s"] for m in d.get("marks") or []}
    for t in d["turns"]:
        n = t["turn"]
        if n == 0:
            continue
        q = t.get("request") or {}
        if t.get("plan_call"):
            pc = t["plan_call"]
            planner_call(S, {**pc, "messages": [{"role": m.get("role"), "text": m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content")),
                                                 "calls": [{"name": c["function"]["name"], "args": c["function"].get("arguments")} for c in m.get("tool_calls") or []]}
                                                for m in pc.get("messages") or []], "cost": pc.get("cost_usd")}, model, first=False)
            _number_plan(S, None)
        if not t.get("tool"):
            continue
        cid = f"call_t{n}"
        r = t.get("result") or {}
        parts = [f"{'FAILED: ' if r.get('success') is False else ''}{r.get('message') or ''}"]
        for c in t.get("checks") or []:
            parts.append(f"done_when check {c['step']} ({'code' if c.get('judge') == 'grounded' else 'LLM judge'}): "
                         f"{c.get('condition')} -> {'PASSED' if c.get('passed') else 'not yet'}: {c.get('reason')}")
        if t.get("plan_diff"):
            parts.append("plan:\n" + "\n".join(t["plan_diff"]))
        for e in t.get("events") or []:
            parts.append(f"event: {json.dumps(e, ensure_ascii=False)}")
        parts.append(f"kitchen after t{n} (the true state; '+' changed this turn, '-' gone):\n"
                     + kitchen_text(t.get("world") or [], t.get("world_diff") or []))
        m = (mapped or {}).get(n) or {}
        if m.get("view"):
            parts.append(map_text(m["view"]))
        text = "\n\n".join(p for p in parts if p)
        pics = [p for p in (imgs.get(n), m.get("img")) if p]
        content = [{"type": "text", "text": text}] + [{"type": "image", "source": {"media_type": "image/jpeg", "path": p}}
                                                      for p in pics] if pics else text
        active = next((s for s in t.get("plan") or [] if s["status"] == "active"), None)
        S.add("agent", t.get("reasoning") or q.get("reply") or "", at=t_run + timedelta(seconds=float(t.get("t") or 0)),
              model_name=model, tool_calls=[{"tool_call_id": cid, "function_name": t["tool"], "arguments": t.get("args") or {}}],
              observation={"results": [{"source_call_id": cid, "content": content}]},
              metrics=_metrics(q.get("prompt_tokens"), q.get("completion_tokens"), q.get("cached"), q.get("cost")),
              extra={"turn": n, "sim_s": t.get("t"), "step": t.get("step"), "active_step": active and active["id"],
                     "task_state": q.get("state"), "kitchen": t.get("world"), "world_diff": t.get("world_diff"),
                     "plan": t.get("plan"), "pose": t.get("pose"), "success_check": t.get("goal"),
                     "checks": t.get("checks"), "video_s": marks.get(n), "duration_s": t.get("duration_s"),
                     "data": t.get("data"),
                     "map": {k: (m.get("view") or {}).get(k) for k in ("belief", "truth", "diff", "placed")} if m else None})


def cook_dir_for(run: Path) -> Path | None:
    """The runs/cook/<x>/ folder whose summary names this run (cook.py, or a replay under codemap.py)."""
    for s in sorted((run.parent / "cook").glob("*/summary.json"), reverse=True):
        try:
            c = json.loads(s.read_text())
        except (OSError, ValueError):
            continue
        if c.get("run") and Path(c["run"]).name == run.name:
            return s.parent
    return None


def _code_keys(steps: list[dict]) -> dict[str, int]:
    """codemap.py's step labels ("<stage>:<label>") -> the index of the trajectory step they ran for."""
    keys, plans, first = {}, 0, {}
    for i, s in enumerate(steps):
        x = s.get("extra") or {}
        stage = x.get("stage")
        if s["source"] == "agent":
            if stage == "recipe search":
                keys.update({"1:setup": i, "1:search": i})
            elif stage == "find.py":
                keys["1:pages"] = i
            elif stage == "translate":
                keys["1:translate"] = i
            elif stage == "extract":
                keys.setdefault("1:extract", i)
            elif stage == "recipe ir checker":
                keys["1:jackjob"] = i
            elif stage == "kitchen map":
                keys.update({"2:setup": i, "2:map": i})
            elif stage == "web_job.py":
                keys["2:job"] = i
            elif stage == "planner":
                first.setdefault("plan", i)
                if x.get("plan_n") is not None:
                    keys[f"3:plan{x['plan_n']}"] = i
            elif x.get("turn") is not None:
                keys[f"3:turn{x['turn']}"] = i
            elif stage == "end":
                keys["3:end"] = i
        elif s["source"] == "system" and stage == "planner":
            keys["3:setup"] = i
        elif s["source"] == "system" and stage == "executor":
            keys["3:exec"] = i
    return keys


def attach_code(steps: list[dict], cook_dir: Path | None) -> dict | None:
    """Each step's share of the code map (extra.repo_code: calls per function id, files read); the table of functions
    and the repo's files go in the trajectory's extra."""
    code = code_steps(cook_dir) if cook_dir else None
    if not code:
        return None
    keys = _code_keys(steps)
    lost, last = [], {}
    for c in code["steps"]:
        key = f"{c['stage']}:{c['label']}"
        i = keys.get(key, last.get(c["stage"]))   # no step of its own (Jack's job compiler): the stage's step before it
        if i is None:
            lost.append(key)
            continue
        last[c["stage"]] = i
        x = steps[i].setdefault("extra", {}).setdefault("repo_code", {"calls": {}, "reads": {}, "labels": []})
        for f, n in c["calls"].items():
            x["calls"][str(f)] = x["calls"].get(str(f), 0) + n
        for f, n in c["reads"].items():
            x["reads"][f] = x["reads"].get(f, 0) + n
        x["labels"].append(c["name"])
    return {"files": code["files"], "funcs": code["funcs"], "stages": sorted({c["stage"] for c in code["steps"]}),
            "unplaced": lost}


def export(run: Path, jobs: Path) -> Path:
    d = load_run(run)
    start = json.loads((run / "start.json").read_text())
    model = (d.get("models") or {}).get("agent")
    t_run = _when(run.name)
    origin = d.get("origin") or {}
    # the recipe was found and prepared before the run (often the day before): its steps are placed just before it,
    # lasting what its LLM calls took, so Harbor's timing bar shows preparation then execution
    prep_s = sum(float(s.get("latency") or 0) for s in origin.get("stages") or []) + 1
    t_find = t_run - timedelta(seconds=prep_s)
    job_name, trial = run.name, f"{d['task']}__{d.get('env')}_s{d.get('seed')}"
    tdir = jobs / job_name / trial
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(exist_ok=True)
    (tdir / "artifacts").mkdir(exist_ok=True)

    video = run / "video.mp4"
    rec = tdir / "agent" / "recording.mp4"
    if video.exists() and not rec.exists():
        try:
            rec.hardlink_to(video)
        except OSError:
            shutil.copy2(video, rec)
    tt = d.get("totals") or {}
    imgs = frames(video, d.get("marks") or [], tdir / "agent" / "frames", None)
    try:
        vdata, mapped = maps(run, tdir / "agent" / "maps")
    except Exception as exc:  # an old run the map cannot read: the trajectory without it
        vdata, mapped = None, {}
        print(f"  (no map for {run.name}: {type(exc).__name__}: {exc})")

    S = Steps(t_find)
    preparation(S, origin)
    t0 = next((t for t in d["turns"] if t["turn"] == 0), None)
    calls = (t0 or {}).get("planning") or []
    S.t = max(S.t, t_run)
    for c in calls:
        if not c.get("turn"):
            planner_call(S, c, model, first=True)
    _number_plan(S, 0)
    executor(S, d, t_run, imgs, model, mapped)
    if d.get("summary"):
        S.add("agent", d["summary"], model_name=model, extra={"stage": "end", "outcome": d.get("outcome")})
    code = attach_code(S.steps, cook_dir_for(run))

    prompt_tok = sum((s.get("metrics") or {}).get("prompt_tokens", 0) for s in S.steps)
    out_tok = sum((s.get("metrics") or {}).get("completion_tokens", 0) for s in S.steps)
    cached = sum((s.get("metrics") or {}).get("cached_tokens", 0) for s in S.steps)
    cost = sum((s.get("metrics") or {}).get("cost_usd", 0) or 0 for s in S.steps)
    traj = {"schema_version": "ATIF-v1.7", "session_id": str(uuid.uuid5(uuid.NAMESPACE_URL, run.name)),
            "agent": {"name": AGENT, "version": str(d.get("git") or "dev"), "model_name": model,
                      "tool_definitions": [{"type": "function", "function": t} for t in d.get("tools") or []] or None,
                      "extra": {"harness": (d.get("agent") or {}).get("harness"), "judge": (d.get("models") or {}).get("judge"),
                                "env": d.get("env"), "config": d.get("config")}},
            "steps": S.steps, "notes": f"Converted from the ChefBot run {run.name} by chefbot/scripts/to_harbor.py",
            "final_metrics": {"total_prompt_tokens": prompt_tok, "total_completion_tokens": out_tok,
                              "total_cached_tokens": cached, "total_cost_usd": round(cost, 6), "total_steps": len(S.steps)},
            "extra": {"world_start": d.get("world_start"), "world_end": d.get("world_end"), "rules": d.get("rules"),
                      "video_marks": d.get("marks"), "find_run": origin.get("find_run"), "repo_code": code}}
    traj["agent"] = {k: v for k, v in traj["agent"].items() if v is not None}
    (tdir / "agent" / "trajectory.json").write_text(json.dumps(traj, indent=1, ensure_ascii=False, default=str))

    gt = d.get("ground_truth") or {}
    reward = 1.0 if gt.get("success") else 0.0
    (tdir / "verifier" / "reward.txt").write_text(f"{int(reward)}\n")
    (tdir / "verifier" / "reward.json").write_text(json.dumps({"reward": reward}))
    (tdir / "verifier" / "test-stdout.txt").write_text(
        f"ChefBot success check (chefbot/environments/success.py) on the final kitchen\njob: {d.get('task_file')}\n"
        f"outcome: {d.get('outcome')}\n\n{_goal_text(d.get('goal_end'))}\n\n"
        f"missing: {gt.get('missing')}\nforbidden present: {gt.get('forbidden_present')}\n\nRESULT: {'PASS' if reward else 'FAIL'}\n")
    (tdir / "artifacts" / "kitchen_start.txt").write_text("\n".join(d.get("world_start") or []) + "\n")
    (tdir / "artifacts" / "kitchen_end.txt").write_text("\n".join(d.get("world_end") or []) + "\n")
    if vdata is not None:  # the synced trace / map / video page, next to the trial (run_viewer.py)
        from chefbot.scripts.run_viewer import page_html

        vdata.update(video="../agent/recording.mp4" if rec.exists() else None, index=None)
        (tdir / "artifacts" / "viewer.html").write_text(page_html(vdata))
    (tdir / "artifacts" / "plan_end.json").write_text(json.dumps([s for s in (d["turns"][-1].get("plan") or [])], indent=1))
    (tdir / "trial.log").write_text((run / "conversation.html").exists() and f"ChefBot run {run}\nsee conversation.html and report.html there\n" or f"ChefBot run {run}\n")

    t_end = t_run + timedelta(seconds=float(tt.get("wall_s") or tt.get("sim_s") or 0))
    provider, _, mname = (model or "unknown/unknown").partition("/")
    agent_cfg = {"name": AGENT, "import_path": None, "model_name": model, "kwargs": {"harness": (d.get("agent") or {}).get("harness")}}
    trial_cfg = {"task": {"path": d.get("task_file")}, "trial_name": trial, "trials_dir": str(jobs / job_name),
                 "agent": agent_cfg, "job_id": str(uuid.uuid5(uuid.NAMESPACE_URL, "job/" + run.name))}
    (tdir / "config.json").write_text(json.dumps(trial_cfg, indent=1))
    trial_res = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, "trial/" + run.name)), "task_name": d["task"], "trial_name": trial,
                 "trial_uri": tdir.resolve().as_uri(), "task_id": {"path": d.get("task_file")}, "source": d.get("env"),
                 "task_checksum": "0" * 64, "config": trial_cfg,
                 "agent_info": {"name": AGENT, "version": str(d.get("git") or "dev"), "model_info": {"name": mname, "provider": provider}},
                 "agent_result": {"n_input_tokens": prompt_tok, "n_cache_tokens": cached, "n_output_tokens": out_tok,
                                  "cost_usd": round(cost, 6), "metadata": {"turns": tt.get("turns"), "failed_actions": tt.get("errors"),
                                                                            "sim_s": tt.get("sim_s"), "outcome": d.get("outcome")}},
                 "verifier_result": {"rewards": {"reward": reward}}, "exception_info": None,
                 "started_at": _iso(t_find), "finished_at": _iso(t_end),
                 "environment_setup": {"started_at": _iso(t_find), "finished_at": _iso(t_run)},
                 "agent_setup": {"started_at": _iso(t_run), "finished_at": _iso(t_run)},
                 "agent_execution": {"started_at": _iso(t_run), "finished_at": _iso(t_end)},
                 "verifier": {"started_at": _iso(t_end), "finished_at": _iso(t_end)}}
    (tdir / "result.json").write_text(json.dumps(trial_res, indent=1))
    jdir = jobs / job_name
    (jdir / "config.json").write_text(json.dumps({"job_name": job_name, "jobs_dir": str(jobs), "n_concurrent_trials": 1,
                                                  "agents": [{"name": AGENT, "model_name": model}],
                                                  "tasks": [{"path": d.get("task_file")}]}, indent=1))
    key = f"{AGENT}__{mname}__{d.get('env')}"
    (jdir / "result.json").write_text(json.dumps({
        "id": trial_cfg["job_id"], "started_at": _iso(t_find)[:-1], "updated_at": _iso(t_end)[:-1], "finished_at": _iso(t_end)[:-1],
        "n_total_trials": 1, "stats": {"n_completed_trials": 1, "n_errored_trials": 0, "n_running_trials": 0, "n_pending_trials": 0,
                                       "n_cancelled_trials": 0, "n_retries": 0,
                                       "evals": {key: {"n_trials": 1, "n_errors": 0, "metrics": [{"mean": reward}], "pass_at_k": {},
                                                       "reward_stats": {"reward": {str(reward): [trial]}}, "exception_stats": {}}},
                                       "n_input_tokens": prompt_tok, "n_cache_tokens": cached, "n_output_tokens": out_tok,
                                       "cost_usd": round(cost, 6)}}, indent=1))
    return tdir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+", help="run folders (runs/<run>)")
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "harbor", help="the jobs folder to write into")
    a = ap.parse_args(argv)
    for r in a.runs:
        print(f"harbor trial: {export(r.resolve(), a.out.resolve())}")
    print(f"browse: <assignment2-harness>/.venv/bin/harbor view {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
