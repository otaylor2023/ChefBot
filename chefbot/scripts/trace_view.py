"""One page to inspect a whole cook run: every LLM call (what it was sent, what it answered, what it cost), every code
check between them, the plan handed to the robot, each executor turn, and the outcome (with the sim video if any).

    python -m chefbot.scripts.trace_view runs/cook/<date>_<dish>            # -> runs/cook/<date>_<dish>/trace.html
    python -m chefbot.scripts.trace_view runs/cook/<date>_<dish> --open

It only reads what the stages already saved:
  recipe_planning/runs/find/<run>/  search.json, candidates.json, translate.json, steps__*/result.json, kitchen_map.json
  runs/<agent run>/                 planner.json, requests/NNNN.json, checks/NNNN.json, run.jsonl, start/end.json, video.mp4
Jack's extraction run does not save its prompt; the page rebuilds it from his code (recipe_ir/llm_extractor.py).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import webbrowser
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _load(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _text(content) -> str:
    """A message's content as text (OpenAI content may be a list of parts)."""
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


def _cost(usage) -> float | None:
    if not isinstance(usage, dict):
        return None
    return usage.get("cost") if usage.get("cost") is not None else usage.get("cost_usd")


def _jack_prompt(source: str) -> tuple[str, str] | None:
    sys.path.insert(0, str(REPO / "recipe_planning"))
    try:
        from recipe_ir.llm_extractor import SYSTEM_PROMPT, user_message
        from recipe_ir.schema import SourceDocument  # noqa: F401
    except Exception:
        try:
            from recipe_ir.llm_extractor import SYSTEM_PROMPT
            return SYSTEM_PROMPT, f"RECIPE TEXT\n<<<\n{source}\n>>>"
        except Exception:
            return None
    return SYSTEM_PROMPT, f"RECIPE TEXT\n<<<\n{source}\n>>>"


def find_stages(find_run: Path) -> list[dict]:
    st = []
    s = _load(find_run / "search.json", {})
    if s:
        st.append({"id": "search", "title": "Find recipe pages on the web", "who": "llm", "model": s.get("model"),
                   "tool": "OpenRouter web search plugin", "cost": _cost(s.get("usage")), "latency": s.get("latency_s"),
                   "messages": _msgs(s.get("messages")), "reply": s.get("reply"),
                   "extra": {"citations": s.get("citations"), "web searches": (s.get("usage") or {}).get(
                       "server_tool_use_details")}})
    c = _load(find_run / "candidates.json")
    meta = _load(find_run / "recipe.meta.json", {})
    if c is not None:
        st.append({"id": "pages", "title": "Check each page has a usable recipe", "who": "code",
                   "what": "Fetch each candidate page; keep it only if its JSON-LD recipe has 2+ steps and 1+ ingredient; "
                           "rank by name match, then by the search's order.",
                   "table": c, "chosen": meta})
    t = _load(find_run / "translate.json", {})
    if t:
        st.append({"id": "translate", "title": "Translate the recipe into English", "who": "llm", "model": t.get("model"),
                   "cost": _cost(t.get("usage")), "latency": t.get("latency_s"), "messages": _msgs(t.get("messages")),
                   "reply": t.get("reply"),
                   "check": {"what": "same number of ingredients and steps as the original",
                             "passed": t.get("same_shape"), "original": t.get("original"), "english": t.get("english")}})
    for d in sorted(glob.glob(str(find_run / "steps__*"))):
        r = _load(Path(d) / "result.json", {})
        if not r:
            continue
        source = (Path(d) / "source.txt").read_text() if (Path(d) / "source.txt").exists() else ""
        prompt = _jack_prompt(source)
        for i, a in enumerate(r.get("attempts", [])):
            st.append({"id": f"extract{i}", "title": f"Extract the recipe into steps (Jack's pipeline){' - ' + a.get('kind') if a.get('kind') != 'extract' else ''}",
                       "who": "llm", "model": (a.get("usage") or {}).get("model"), "cost": (a.get("usage") or {}).get("cost_usd"),
                       "latency": (a.get("usage") or {}).get("latency_s"),
                       "messages": ([{"role": "system", "text": prompt[0]}, {"role": "user", "text": prompt[1]}] if prompt else []),
                       "note": "Prompt rebuilt from recipe_ir/llm_extractor.py (his run saves only the reply)."
                               + (" A repair call also gets the checker's findings and the previous answer." if a.get("kind") != "extract" else ""),
                       "reply": a.get("raw"), "error": a.get("error")})
        st.append({"id": "extract_check", "title": "Check the extracted recipe", "who": "code",
                   "what": "Jack's deterministic checker: schema, evidence quotes, step graph; one repair call if it fails.",
                   "summary": r.get("summary"), "repair": r.get("repair_decision"),
                   "steps": _load(Path(d) / "actions.json")})
    k = _load(find_run / "kitchen_map.json", {})
    if k:
        st.append({"id": "map", "title": "Map ingredients and tools onto this kitchen", "who": "llm", "model": k.get("model"),
                   "cost": k.get("cost_usd"), "messages": _msgs(k.get("messages")), "reply": k.get("reply"),
                   "check": {"what": "code refuses any kind the kitchen doesn't have", "refused": k.get("refused"),
                             "items": k.get("items")}})
    return st


def agent_stages(run: Path, job: dict | None) -> tuple[list[dict], dict]:
    st = []
    if job:
        st.append({"id": "job", "title": "The kitchen job built from it", "who": "code",
                   "what": "web_job.py: one of each mapped food (perishables in the fridge), cookware, tools, a plate; the "
                           "request for the planner; the success check the run is judged on (not shown to the agents).",
                   "job": {k: job.get(k) for k in ("goal", "user", "source", "symbolic", "robocasa") if job.get(k)},
                   "prompt": job.get("prompt")})
    p = _load(run / "planner.json", {})
    for i, call in enumerate(p.get("calls", [])):
        st.append({"id": f"plan{i}", "title": "Plan the dish" if call.get("kind") == "plan" else f"Replan: {call.get('reason') or ''}",
                   "who": "llm", "model": None, "cost": call.get("cost_usd"), "messages": _msgs(call.get("messages")),
                   "transcript": call.get("transcript"), "rejected": call.get("rejected"),
                   "note": "Each submit_plan goes through check_plan (code): every done_when and deadline must be in the "
                           "kitchen's words and the deadline arithmetic must leave 30 s to spare; a refused plan comes back "
                           "to the planner with the problems.",
                   "plan": call.get("plan"), "refused": call.get("refused"), "questions": call.get("questions")})
    start, end = _load(run / "start.json", {}), _load(run / "end.json", {})
    events = [json.loads(line) for line in (run / "run.jsonl").read_text().splitlines() if line.strip()] if (run / "run.jsonl").exists() else []
    reqs = sorted(glob.glob(str(run / "requests" / "*.json")))
    system, tools, turns = None, None, {}
    for f in reqs:
        q = _load(Path(f), {})
        msgs = q.get("messages") or []
        if system is None and msgs:
            system, tools = _text(msgs[0].get("content")), [t["function"]["name"] for t in q.get("tools", [])]
        resp = ((q.get("response") or {}).get("choices") or [{}])[0].get("message") or {}
        turns[q.get("turn")] = {"window": _msgs(msgs[1:-1]), "state": _text(msgs[-1].get("content")) if msgs else "",
                                "reply": resp.get("content") or "", "calls": _msgs([resp])[0].get("calls", []) if resp else [],
                                "cost": _cost((q.get("response") or {}).get("usage")),
                                "tokens": ((q.get("response") or {}).get("usage") or {}).get("prompt_tokens")}
    for e in events:
        t = turns.setdefault(e.get("turn"), {})
        if e["kind"] == "action":
            t.update({"step": e.get("step"), "tool": e.get("tool"), "args": e.get("args"), "result": e.get("result"),
                      "t": e.get("t")})
        elif e["kind"] == "plan_edit":
            t.setdefault("edits", []).append({"step": e.get("step"), "change": e.get("change"), "reason": e.get("reason")})
        elif e["kind"] == "check":
            c = _load(run / e["file"], {}) if e.get("file") else {}
            t.setdefault("checks", []).append({**{k: e.get(k) for k in ("step", "condition", "passed", "reason", "source")},
                                               "observation": c.get("observation"), "judge": c.get("judge_reply")})
        elif e["kind"] not in ("planner",):
            t.setdefault("events", []).append(e)
    st.append({"id": "exec", "title": "The robot carries out the plan", "who": "llm", "model": (start.get("models") or {}).get("agent"),
               "judge": (start.get("models") or {}).get("judge"), "system": system, "tools": tools,
               "turns": [dict(turn=k, **v) for k, v in sorted(turns.items(), key=lambda kv: kv[0] or 0) if k],
               "cost": (end.get("totals") or {}).get("cost_usd")})
    video = run / "video.mp4"
    outcome = {"outcome": end.get("outcome"), "summary": end.get("summary"), "ground_truth": end.get("ground_truth"),
               "totals": end.get("totals"), "world_start": start.get("world"), "world_end": end.get("world"),
               "plan_end": end.get("live_plan"), "env": start.get("env"), "seed": start.get("seed"),
               "video": str(video) if video.exists() else None, "config": start.get("config")}
    return st, outcome


STAGE_START = {1: "find_recipe.py starts: imports and arguments",
               2: "web_job.py starts: imports, arguments, reads the recipe, makes the LLM client",
               3: "run_agent.py starts: loads the job, builds the kitchen, the robot's tools and the LLM clients"}
STEP_NAMES = {"search": "web search for recipe pages", "pages": "fetch and check each page", "translate": "translate",
              "extract": "Jack's extraction pipeline (extract, check, repair)", "jackjob": "Jack's job compiler",
              "map": "map ingredients onto the kitchen", "job": "write the kitchen job",
              "exec": "the executor starts (before turn 1)", "end": "the run ends: ground truth, end.json, reports"}


def _card_for(stage: int, label: str) -> tuple[str, int | None]:
    """The trace card (and executor turn) a codemap step belongs to."""
    if label == "setup":
        return {1: "search", 2: "map", 3: "job"}[stage], None
    if label.startswith("turn"):
        return "exec", int(label[4:])
    return {"extract": "extract_check", "jackjob": "extract_check", "end": "outcome"}.get(label, label), None


def code_steps(cook_dir: Path) -> dict | None:
    """codemap.py's records for the three stages (code_1.json ...), as one list of steps over one table of functions."""
    files = sorted(str(p.relative_to(REPO)) for top in ("chefbot", "recipe_planning") for p in (REPO / top).rglob("*.py")
                   if not {"tests", "__pycache__", "runs"} & set(p.relative_to(REPO).parts))
    funcs, steps, index = [], [], {}
    for stage in (1, 2, 3):
        rec = _load(cook_dir / f"code_{stage}.json")
        if not rec:
            continue
        local = {}
        for i, (file, name, line) in enumerate(rec["funcs"]):
            key = (file, name, line)
            if key not in index:
                index[key] = len(funcs)
                funcs.append([file, name, line])
            local[str(i)] = index[key]
        for s in rec["steps"]:
            card, turn = _card_for(stage, s["label"])
            lab = s["label"]
            name = (STAGE_START[stage] if lab == "setup" else f"executor turn {turn}" if turn else
                    ("the planner plans the dish" if lab == "plan0" else f"the planner replans ({lab})")
                    if lab.startswith("plan") else STEP_NAMES.get(lab, lab))
            steps.append({"stage": stage, "label": s["label"], "name": name, "card": card, "turn": turn,
                          "calls": {local[f]: n for f, n in s["calls"].items()}, "reads": s["reads"]})
    if not steps:
        return None
    used = {f[0] for f in funcs} | {r for s in steps for r in s["reads"]}
    return {"repo": str(REPO), "files": sorted(set(files) | used), "funcs": funcs, "steps": steps}


def build(cook_dir: Path) -> Path:
    summary = _load(cook_dir / "summary.json", {})
    if not summary.get("run"):
        raise ValueError(f"{cook_dir}/summary.json names no agent run: the cook stage printed no conversation path")
    # A job cooked with --job that was not downloaded through the book (a favourite, or one written elsewhere) has no
    # web search behind it: the trace then starts at the job, with no find stages.
    find_run = Path(summary["find_run"]) if summary.get("find_run") else None
    run = Path(summary["run"])
    job = yaml.safe_load(Path(summary["job"]).read_text()) if summary.get("job") and Path(summary["job"]).exists() else None
    stages = find_stages(find_run) if find_run else []
    more, outcome = agent_stages(run, job)
    stages += more
    out = cook_dir / "trace.html"
    if outcome.get("video"):
        outcome["video"] = os.path.relpath(outcome["video"], cook_dir)
    data = {"dish": summary.get("dish"), "result": summary.get("result"), "url": summary.get("url"),
            "recipe": summary.get("recipe"), "run_line": summary.get("run_line"), "stages": stages, "outcome": outcome,
            "code": code_steps(cook_dir),
            "paths": {"find_run": str(find_run) if find_run else None, "run": str(run), "job": summary.get("job"),
                      "conversation": str(run / "conversation.html")}}
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    out.write_text(PAGE.replace("__DATA__", blob).replace("__TITLE__", f"Cook trace: {summary.get('dish')}"))
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f7f6f3;--panel:#fff;--ink:#1f1e1c;--mute:#6b6862;--line:#e3e0da;--llm:#5b4fd6;--llmbg:#efedff;--code:#2f7a4a;
--codebg:#e5f4e4;--readbg:#e4eefb;--bad:#b4332c;--badbg:#fbebeb;--warn:#9a6a00;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#171715;--panel:#21201e;--ink:#ecebe8;--mute:#9d9a93;--line:#34322e;
--llm:#a89ffb;--llmbg:#2b2846;--code:#7fcf96;--codebg:#1f3326;--readbg:#1f2c3d;--bad:#f08a83;--badbg:#3a2321;--warn:#e0b44c;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#171715;--panel:#21201e;--ink:#ecebe8;--mute:#9d9a93;--line:#34322e;
--llm:#a89ffb;--llmbg:#2b2846;--code:#7fcf96;--codebg:#1f3326;--readbg:#1f2c3d;--bad:#f08a83;--badbg:#3a2321;--warn:#e0b44c;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,system-ui,sans-serif}
header{padding:20px 24px 12px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mute)}.wrap{display:grid;grid-template-columns:240px minmax(0,1fr);min-height:100vh}.wrap.has-code{grid-template-columns:240px minmax(0,1fr) 400px}
nav{border-right:1px solid var(--line);padding:12px;position:sticky;top:0;height:100vh;overflow:auto;background:var(--panel)}
nav a{display:flex;gap:8px;align-items:flex-start;padding:7px 8px;border-radius:6px;color:var(--ink);text-decoration:none;font-size:13px}
nav a:hover{background:var(--bg)}main{padding:20px 24px;max-width:1100px;min-width:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:0 0 18px}
.card h2{font-size:16px;margin:0 0 6px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font-size:11px;font-weight:600;padding:2px 7px;border-radius:99px;white-space:nowrap}
.llm{background:var(--llmbg);color:var(--llm)}.code{background:var(--codebg);color:var(--code)}
.bad{background:var(--badbg);color:var(--bad)}.meta{color:var(--mute);font-size:12px}
pre{font:12px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);
border-radius:6px;padding:10px;margin:6px 0;max-height:420px;overflow:auto}
details{margin:6px 0}summary{cursor:pointer;color:var(--mute);font-size:13px}summary b{color:var(--ink)}
.role{font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.04em;color:var(--mute);margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:12px}.ok{color:var(--code)}.no{color:var(--bad)}
.turn{border-top:1px solid var(--line);padding:6px 0}.turn>summary{display:flex;gap:10px;color:var(--ink);list-style:none}
.turn>summary::-webkit-details-marker{display:none}.tn{font:12px var(--mono);color:var(--mute);min-width:38px}
.call{font:12px var(--mono)}.filter{display:flex;gap:8px;margin:8px 0 10px;flex-wrap:wrap}
.filter input{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-width:240px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}video{width:100%;border-radius:8px;background:#000}
.dot{width:8px;height:8px;border-radius:50%;margin-top:6px;flex:none}.dl{background:var(--llm)}.dc{background:var(--code)}
#code{border-left:1px solid var(--line);background:var(--panel);position:sticky;top:0;height:100vh;overflow:auto;padding:12px 12px 40px;font-size:13px}
#code h3{font-size:14px;margin:0 0 2px}.cnav{display:flex;gap:6px;margin:8px 0;flex-wrap:wrap}
.cnav button,.cbtn{font:12px -apple-system,system-ui,sans-serif;border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:6px;padding:3px 8px;cursor:pointer}
.cnav button:hover,.cbtn:hover{border-color:var(--code)}.cbtn{margin-left:auto;font-weight:500}.cbtn.on{background:var(--codebg);color:var(--code);border-color:var(--code)}
.tbtn{padding:1px 6px;font-size:11px;margin:0;align-self:flex-start}
.tree{font:12px/1.55 var(--mono)}.tree details{margin:0 0 0 12px}.tree>details{margin-left:0}.tree summary{color:var(--ink);font-size:12px}
.tree .f{margin-left:26px;color:var(--mute);opacity:.55;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tree .f.u,.tree .f.r{opacity:1;color:var(--ink);cursor:pointer;border-radius:4px;padding:0 4px;margin-left:22px}
.tree .f.u{background:var(--codebg)}.tree .f.r{background:var(--readbg)}.tree .f.n::after{content:" new";color:var(--warn);font-weight:700;font-size:10px}
.tree .n{color:var(--mute);font-size:11px}.fns{margin:2px 0 4px 34px;font:11px/1.5 var(--mono)}.fns a{color:var(--llm);text-decoration:none}
.fns div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.key{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:var(--mute);margin:6px 0}
.key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px;vertical-align:-1px}
.card.sel,.turn.sel{outline:2px solid var(--code);outline-offset:2px;border-radius:8px}
@media (max-width:1200px){.wrap.has-code{grid-template-columns:200px minmax(0,1fr) 340px}}
@media (max-width:800px){.wrap,.wrap.has-code{grid-template-columns:1fr}#code{position:static;height:auto;border-left:0;border-top:1px solid var(--line)}nav{position:static;height:auto;border-right:0}.grid2{grid-template-columns:1fr}main{padding:16px}}
</style></head><body>
<header><h1 id="h"></h1><div class="sub" id="sub"></div></header>
<div class="wrap" id="wrap"><nav id="nav"></nav><main id="main"></main><aside id="code" hidden></aside></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const money=c=>c==null?'':'$'+Number(c).toFixed(c<0.01?4:3);
const pre=(s,open)=>`<pre>${esc(typeof s==='string'?s:JSON.stringify(s,null,1))}</pre>`;
const fold=(label,body,open)=>`<details${open?' open':''}><summary>${label}</summary>${body}</details>`;
const pretty=s=>{try{return JSON.stringify(JSON.parse(String(s).replace(/^```(json)?|```$/g,'').trim()),null,1)}catch(e){return s}};
function msgs(ms){return ms.map(m=>`<div class="role">${esc(m.role)}${m.calls?' → tool call':''}</div>`+
  (m.role==='system'?fold(`<b>system prompt</b> (${m.text.length.toLocaleString()} chars)`,pre(m.text)):pre(m.text||''))+
  (m.calls||[]).map(c=>pre(c.name+'('+c.args+')')).join('')).join('')}
let total=0;const cards=[],nav=[];
const cbtn=id=>D.code&&D.code.steps.some(x=>x.card===id)?`<button class="cbtn" data-card="${id}">code used</button>`:'';
D.stages.forEach((s,i)=>{
  const who=s.who==='llm'?`<span class="badge llm">LLM${s.model?' · '+esc(s.model):''}</span>`:`<span class="badge code">code</span>`;
  if(s.cost) total+=Number(s.cost);
  let b=`<h2>${i+1}. ${esc(s.title)} ${who}${cbtn(s.id)}</h2><div class="meta">${[s.tool,s.cost!=null?money(s.cost):'',s.latency?s.latency+' s':''].filter(Boolean).join(' · ')}</div>`;
  if(s.what) b+=`<p>${esc(s.what)}</p>`;
  if(s.note) b+=`<p class="meta">${esc(s.note)}</p>`;
  if(s.messages&&s.messages.length) b+=fold('<b>What it was sent</b>',msgs(s.messages),true);
  if(s.reply!=null) b+=fold('<b>What it answered</b>',pre(pretty(s.reply)),true);
  if(s.error) b+=`<p class="no">error: ${esc(s.error)}</p>`;
  if(s.extra) b+=fold('details',pre(s.extra));
  if(s.check){const c=s.check;b+=`<h3 style="font-size:13px;margin:12px 0 4px"><span class="badge code">code check</span> ${esc(c.what)}</h3>`;
    if('passed' in c) b+=`<p class="${c.passed?'ok':'no'}">${c.passed?'passed':'failed'}: original ${esc(JSON.stringify(c.original))}, English ${esc(JSON.stringify(c.english))}</p>`;
    if(c.items) b+=`<table><tr><th>recipe says</th><th>kitchen kind</th><th>served</th><th>why</th></tr>${c.items.map(it=>`<tr><td>${esc(it.recipe)}</td><td>${it.kind?esc(it.kind):'<span class="meta">left out</span>'}</td><td>${it.served===false?'no':''}</td><td class="meta">${esc(it.why)}</td></tr>`).join('')}</table>`;
    if(c.refused&&c.refused.length) b+=`<p class="no">refused: ${c.refused.map(r=>esc(r.recipe+': '+r.problem)).join('; ')}</p>`;}
  if(s.table){const rows=Array.isArray(s.table)?s.table:(s.table.kept||[]).concat(s.table.dropped||s.table.rejected||[]);
    b+=`<table><tr><th>#</th><th>page</th><th>kept</th><th>why</th></tr>${rows.map((r,j)=>`<tr><td>${r.rank??j+1}</td><td>${esc(r.title||'')}<br><span class="meta">${esc(r.url||'')}</span></td><td class="${r.kept||r.ok?'ok':'no'}">${r.kept||r.ok?'yes':'no'}</td><td class="meta">${esc(r.reason||r.why||'')}</td></tr>`).join('')}</table>`;
    if(s.chosen&&s.chosen.url) b+=`<p>Chosen: <b>${esc(s.chosen.title||'')}</b> <span class="meta">${esc(s.chosen.url)}</span></p>`;}
  if(s.summary) b+=pre(s.summary)+`<p class="meta">repair: ${esc(s.repair)}</p>`;
  if(s.steps) b+=fold('<b>The extracted steps</b> (actions.json)',pre(s.steps));
  if(s.job) b+=fold('<b>The request the planner gets</b>',pre(s.prompt),true)+fold('<b>Kitchen objects and success check</b>',pre(s.job));
  if(s.transcript) b+=fold('<b>Its tool calls</b> (submit_plan, ask_user, cannot_do) and what came back',pre(s.transcript),true);
  if(s.rejected&&s.rejected.length) b+=fold(`<b class="no">${s.rejected.length} plan(s) refused by check_plan</b>`,pre(s.rejected),true);
  if(s.plan) b+=`<h3 style="font-size:14px;margin:14px 0 4px">The plan handed to the robot</h3><p>${esc(s.plan.goal)}</p><table><tr><th>step</th><th>goal</th><th>done_when <span class="badge code">checked by code</span></th><th>after</th></tr>${s.plan.steps.map(t=>`<tr><td>${esc(t.id)}</td><td>${esc(t.goal)}${t.hint?`<div class="meta">${esc(t.hint)}</div>`:''}${t.deadline?`<div class="no meta">deadline: ${esc(t.deadline)}</div>`:''}</td><td class="call">${esc(t.done_when)}</td><td>${esc((t.depends_on||[]).join(', '))}</td></tr>`).join('')}</table>`;
  if(s.refused) b+=`<p class="no">cannot_do: ${esc(s.refused)}</p>`;
  if(s.id==='exec') b+=execCard(s);
  cards.push(`<section class="card" id="${s.id}">${b}</section>`);
  nav.push(`<a href="#${s.id}"><span class="dot ${s.who==='llm'?'dl':'dc'}"></span><span>${i+1}. ${esc(s.title)}${s.cost?` <span class="meta">${money(s.cost)}</span>`:''}</span></a>`);
});
function execCard(s){
  const T=s.turns;let h=`<p>Executor <span class="badge llm">LLM · ${esc(s.model)}</span>, one tool call per turn. Each turn it is sent the system prompt, its last few calls and the TASK STATE (rebuilt every turn). When it calls complete, the step's done_when is checked against the kitchen's state: <span class="badge code">code</span> when grounded, else the <span class="badge llm">LLM judge · ${esc(s.judge)}</span>.</p>`;
  h+=fold(`<b>Executor system prompt</b> (same every turn) and its ${(s.tools||[]).length} tools`,pre(s.system)+pre((s.tools||[]).join(', ')));
  const used={},bad={};T.forEach(t=>{if(!t.tool)return;used[t.tool]=(used[t.tool]||0)+1;if(t.result&&t.result.success===false)bad[t.tool]=(bad[t.tool]||0)+1});
  const never=(s.tools||[]).filter(n=>!used[n]);
  h+=`<h3 style="font-size:14px;margin:14px 0 4px">Tools it called</h3><table><tr><th>tool</th><th>calls</th><th>failed</th><th>turns</th></tr>${Object.entries(used).sort((a,b)=>b[1]-a[1]).map(([n,k])=>`<tr><td class="call">${esc(n)}</td><td>${k}</td><td class="${bad[n]?'no':''}">${bad[n]||''}</td><td class="meta">${T.filter(t=>t.tool===n).map(t=>'t'+t.turn).join(' ')}</td></tr>`).join('')}</table>`+
    (never.length?`<p class="meta">Offered but never called: ${never.map(esc).join(', ')}</p>`:'');
  h+=`<div class="filter"><input id="q" placeholder="filter turns (tool, step, word)"><label><input type="checkbox" id="onlyf"> failures and checks only</label></div><div id="turns">`;
  T.forEach(t=>{const ok=t.result?t.result.success!==false:true;const ck=(t.checks||[]);
    const flag=!ok?'<span class="badge bad">failed</span>':'';const cks=ck.map(c=>`<span class="badge ${c.passed?'code':'bad'}">check ${esc(c.step)} ${c.passed?'✓':'✗'}</span>`).join(' ');
    h+=`<details class="turn" id="turn-${t.turn}" data-f="${!ok||ck.length?1:0}" data-s="${esc([t.tool,t.step,t.reply,JSON.stringify(t.args),t.result&&t.result.message].join(' ').toLowerCase())}"><summary><span class="tn">t${t.turn}</span><span class="meta" style="min-width:28px">${esc(t.step||'')}</span><span style="flex:1"><span class="call">${esc(t.tool||'')}(${esc(t.args?Object.values(t.args).map(v=>JSON.stringify(v)).join(', '):'')})</span> ${flag} ${cks}<br><span class="meta">${esc((t.result&&t.result.message)||'')}</span></span><span class="meta">${money(t.cost)}</span>${D.code?`<button class="cbtn tbtn" data-turn="${t.turn}">code</button>`:''}</summary>`+
      `<div style="padding-left:48px">`+(t.reply?`<div class="role">its words</div>${pre(t.reply)}`:'')+
      fold('<b>TASK STATE it was sent</b>',pre(t.state))+
      fold(`its recent calls in the window (${(t.window||[]).length} messages)`,msgs(t.window||[]))+
      (t.calls||[]).map(c=>`<div class="role">its call</div>${pre(c.name+'('+c.args+')')}`).join('')+
      `<div class="role">result</div>${pre(t.result)}`+
      ck.map(c=>`<div class="role">done_when check: ${c.source==='complete'?'on complete':esc(c.source)} · ${c.judge==='grounded'?'code':'LLM judge'}</div>${pre(`${c.condition}\n→ ${c.passed?'PASSED':'NOT YET'}: ${c.reason}${c.judge&&c.judge!=='grounded'?'\njudge said: '+c.judge:''}\n\nkitchen state it was judged on:\n${c.observation||''}`)}`).join('')+
      ((t.edits||[]).length?`<div class="role">plan edits</div>${pre(t.edits.map(e=>`${e.step||'plan'}: ${e.change}${e.reason?'  ('+e.reason+')':''}`).join('\n'))}`:'')+
      ((t.events||[]).length?`<div class="role">events</div>${pre(t.events)}`:'')+`</div></details>`});
  return h+'</div>';
}
const O=D.outcome,gt=O.ground_truth||{},tt=O.totals||{};
let ob=`<h2>Outcome <span class="badge ${gt.success?'code':'bad'}">${gt.success?'SUCCESS':'FAILURE'}</span>${cbtn('outcome')}</h2><p>${esc(O.summary)}</p>`+
  `<p class="meta">${esc(O.env)} · seed ${esc(O.seed)} · ${tt.turns} turns · ${tt.checks} checks (${tt.check_failures} not yet) · ${Math.round(tt.sim_s||0)} s sim · ${Math.round(tt.wall_s||0)} s wall · run ${money(tt.cost_usd)}</p>`+
  (gt.missing&&gt.missing.length?`<p class="no">missing: ${esc(gt.missing.join('; '))}</p>`:'')+(gt.forbidden_present&&gt.forbidden_present.length?`<p class="no">forbidden: ${esc(gt.forbidden_present.join('; '))}</p>`:'')+
  (O.video?`<video controls src="${esc(O.video)}"></video>`:`<p class="meta">No video: this run is in the symbolic kitchen (text state only). Run with --env robocasa --video to watch it.</p>`)+
  `<div class="grid2"><div><div class="role">kitchen at the start</div>${pre((O.world_start||[]).join('\n'))}</div><div><div class="role">kitchen at the end</div>${pre((O.world_end||[]).join('\n'))}</div></div>`+
  fold('the plan as it ended (statuses, notes, added steps)',pre(O.plan_end));
cards.push(`<section class="card" id="outcome">${ob}</section>`);
nav.push(`<a href="#outcome"><span class="dot dc"></span><span>Outcome</span></a>`);
document.getElementById('h').textContent=`${D.dish}: ${D.result||''}`;
document.getElementById('sub').innerHTML=`${esc(D.recipe||'')} · <a href="${esc(D.url||'')}">${esc(D.url||'')}</a><br>${esc(D.run_line||'')} · all LLM calls ${money(total)}`;
document.getElementById('nav').innerHTML=nav.join('');document.getElementById('main').innerHTML=cards.join('');
const q=document.getElementById('q'),of=document.getElementById('onlyf');
function filt(){const v=(q.value||'').toLowerCase();document.querySelectorAll('.turn').forEach(e=>{e.style.display=((!v||e.dataset.s.includes(v))&&(!of.checked||e.dataset.f==='1'))?'':'none'})}
q&&q.addEventListener('input',filt);of&&of.addEventListener('change',filt);
const C=D.code;
if(C){
  const P=document.getElementById('code');P.hidden=false;document.getElementById('wrap').classList.add('has-code');
  const seen=new Set();
  C.steps.forEach((s,i)=>{s.i=i;s.files=new Set(Object.keys(s.calls).map(f=>C.funcs[f][0]).concat(Object.keys(s.reads)));
    s.newf=new Set([...s.files].filter(f=>!seen.has(f)));s.files.forEach(f=>seen.add(f))});
  const root={d:{},f:[]};
  C.files.forEach(p=>{const parts=p.split('/');let n=root;parts.slice(0,-1).forEach(x=>{n=n.d[x]=n.d[x]||{d:{},f:[]}});n.f.push(p)});
  let cur=null,openFile=new Set();
  const stageName={1:'stage 1 · find the recipe (recipe_planning/find_recipe.py)',2:'stage 2 · map onto the kitchen (chefbot/scripts/web_job.py)',3:'stage 3 · plan and cook (chefbot/scripts/run_agent.py)'};
  function pick(list,title,sub){
    const calls={},reads={},files=new Set(),newf=new Set();
    list.forEach(s=>{for(const[f,n] of Object.entries(s.calls))calls[f]=(calls[f]||0)+n;
      for(const[r,n] of Object.entries(s.reads))reads[r]=(reads[r]||0)+n;s.files.forEach(f=>files.add(f));s.newf.forEach(f=>newf.add(f))});
    const byFile={};for(const[f,n] of Object.entries(calls)){const[file,name,line]=C.funcs[f];(byFile[file]=byFile[file]||[]).push([name,line,n])}
    return {title,sub,byFile,reads,files,newf,nfn:Object.keys(calls).length};
  }
  function under(n,fs){return n.f.some(f=>fs.has(f))||Object.values(n.d).some(c=>under(c,fs))}
  function count(n,fs){return n.f.filter(f=>fs.has(f)).length+Object.values(n.d).reduce((a,c)=>a+count(c,fs),0)}
  function tree(n,path,V){
    let h='';
    Object.keys(n.d).sort().forEach(k=>{const c=n.d[k],u=count(c,V.files);
      h+=`<details${u?' open':''}><summary>${esc(k)}/ ${u?`<span class="n">${u} used</span>`:''}</summary>${tree(c,path+k+'/',V)}</details>`});
    n.f.slice().sort().forEach(f=>{const nm=f.split('/').pop(),fn=V.byFile[f],rd=V.reads[f];
      const cls=fn?'u':rd?'r':'';
      h+=`<div class="f ${cls}${V.newf.has(f)?' n':''}" data-file="${esc(f)}" title="${esc(f)}">${esc(nm)} ${fn?`<span class="n">${fn.length} fn</span>`:rd?'<span class="n">read</span>':''}</div>`;
      if(fn&&openFile.has(f))h+=`<div class="fns">${fn.sort((a,b)=>a[1]-b[1]).map(([name,line,k])=>`<div><a href="vscode://file/${esc(C.repo)}/${esc(f)}:${line}" title="open in VS Code">${esc(f.split('/').pop())}:${line}</a> ${esc(name)} <span class="n">×${k}</span></div>`).join('')}</div>`;});
    return h;
  }
  function render(V){
    cur=V;
    P.innerHTML=`<h3>Code used: ${esc(V.title)}</h3><div class="meta">${esc(V.sub||'')}</div>`+
      `<div class="cnav"><button id="cprev">‹ prev step</button><button id="cnext">next step ›</button><button id="call">whole run</button></div>`+
      `<div class="meta">${V.files.size} files · ${V.nfn} functions${Object.keys(V.reads).length?` · ${Object.keys(V.reads).length} files read`:''}${V.newf.size?` · ${V.newf.size} new in this step`:''}</div>`+
      `<div class="key"><span><i style="background:var(--codebg);border:1px solid var(--code)"></i>code that ran</span><span><i style="background:var(--readbg);border:1px solid var(--llm)"></i>file read (prompt, job, table)</span><span><b style="color:var(--warn)">new</b> first used here</span></div>`+
      `<p class="meta">Click a highlighted file for its functions (line, calls); the line opens in VS Code.</p><div class="tree">${tree(root,'',V)}</div>`;
    P.querySelector('#cprev').onclick=()=>step(V.idx==null?0:V.idx-1);
    P.querySelector('#cnext').onclick=()=>step(V.idx==null?0:V.idx+1);
    P.querySelector('#call').onclick=()=>{mark(null);render(Object.assign(pick(C.steps,'the whole run','all three stages'),{idx:null}))};
    P.querySelectorAll('.f.u').forEach(e=>e.onclick=()=>{const f=e.dataset.file;openFile.has(f)?openFile.delete(f):openFile.add(f);const top=P.scrollTop;render(cur);P.scrollTop=top});
  }
  function mark(el){document.querySelectorAll('.sel').forEach(e=>e.classList.remove('sel'));document.querySelectorAll('.cbtn.on').forEach(e=>e.classList.remove('on'));
    if(el){el.classList.add('sel');el.scrollIntoView({behavior:'smooth',block:'start'})}}
  function step(i){
    i=Math.max(0,Math.min(C.steps.length-1,i));const s=C.steps[i];
    const el=s.turn?document.getElementById('turn-'+s.turn):document.getElementById(s.card);
    if(s.turn&&el)el.open=true;
    mark(el);
    render(Object.assign(pick([s],`${i+1}/${C.steps.length} · ${s.name}`,stageName[s.stage]),{idx:i}));
  }
  document.addEventListener('click',e=>{const b=e.target.closest('.cbtn');if(!b||b.closest('#code'))return;e.preventDefault();e.stopPropagation();
    if(b.dataset.turn){step(C.steps.findIndex(s=>s.turn==b.dataset.turn));}
    else{const list=C.steps.filter(s=>s.card===b.dataset.card),card=document.getElementById(b.dataset.card);
      mark(card);b.classList.add('on');
      render(Object.assign(pick(list,card.querySelector('h2').firstChild.textContent.trim(),list.map(s=>s.name).join(' + ')),{idx:list[0].i}));}
  },true);
  render(Object.assign(pick(C.steps,'the whole run','all three stages · press next step to walk through it'),{idx:null}));
}
</script></body></html>"""


def artifact_page(page: Path) -> Path:
    """The trace page without its document skeleton (the Artifact publisher adds its own): trace.artifact.html."""
    html = page.read_text()
    head, _, rest = html.partition("<title>")
    body = rest.replace("</head><body>", "", 1).rsplit("</body></html>", 1)[0]
    out = page.with_name("trace.artifact.html")
    out.write_text('<title>' + body)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cook_dir", type=Path, help="a runs/cook/<date>_<dish> folder (cook.py's summary.json)")
    ap.add_argument("--open", action="store_true", help="open it in the browser")
    a = ap.parse_args(argv)
    out = build(a.cook_dir.resolve())
    print(f"trace: {out}")
    if a.open:
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
