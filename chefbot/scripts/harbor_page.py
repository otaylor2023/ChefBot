"""One static page for a Harbor trial, laid out like `harbor view`'s trial page (header, outcome, tokens, timing, tabs,
the trajectory as numbered steps), plus what a kitchen robot needs next to it: the video, seeked to the selected step,
and the state at that step (the true kitchen, the TASK STATE the agent was sent, the plan, the success check).

    python -m chefbot.scripts.harbor_page runs/harbor/<job>/<trial>        # -> <trial>/trial.html
    python -m chefbot.scripts.harbor_page runs/harbor/<job>/<trial> --open

It reads only Harbor's files (agent/trajectory.json, result.json, config.json, verifier/, artifacts/,
agent/recording.mp4), so it also opens the assignment's trials (no kitchen panel then: their steps have no state).
chefbot/scripts/to_harbor.py writes ChefBot runs in this layout, with the state in each step's `extra`.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path


def _read(p: Path, as_json=False):
    try:
        t = p.read_text()
        return json.loads(t) if as_json else t
    except (OSError, ValueError):
        return None


def build(trial: Path, video: str | None = None) -> Path:
    traj = _read(trial / "agent" / "trajectory.json", True) or {"steps": []}
    data = {"trial": trial.name, "job": trial.parent.name, "path": str(trial), "trajectory": traj,
            "result": _read(trial / "result.json", True) or {}, "config": _read(trial / "config.json", True) or {},
            "verifier": {f: _read(trial / "verifier" / f) for f in ("test-stdout.txt", "test-stderr.txt", "reward.txt")},
            "artifacts": {p.name: _read(p) for p in sorted((trial / "artifacts").glob("*")) if p.is_file() and p.stat().st_size < 200_000},
            "video": video or ("agent/recording.mp4" if (trial / "agent" / "recording.mp4").exists() else None)}
    out = trial / "trial.html"
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    out.write_text(PAGE.replace("__DATA__", blob).replace("__TITLE__", trial.name))
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap">
<style>
:root{--bg:#ffffff;--alt:#f7f7f7;--ink:#111111;--mute:#6b6b6b;--faint:#9a9a9a;--line:#e3e3e3;--chip:#efefef;--bar1:#a3a3a3;--bar2:#737373;--bar3:#525252;
--sel:#2563eb;--selbg:#eef3fe;--ok:#15803d;--okbg:#e7f6ec;--bad:#b91c1c;--badbg:#fdecec;--warn:#92600a;--warnbg:#fdf4e1;
--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d0d0d;--alt:#161616;--ink:#ececec;--mute:#a0a0a0;--faint:#777;--line:#2a2a2a;--chip:#232323;
--bar1:#5c5c5c;--bar2:#8a8a8a;--bar3:#b5b5b5;--sel:#7aa7ff;--selbg:#16213a;--ok:#6fd38f;--okbg:#14301e;--bad:#ff8f8f;--badbg:#3a1616;--warn:#f0c062;--warnbg:#352812;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0d0d0d;--alt:#161616;--ink:#ececec;--mute:#a0a0a0;--faint:#777;--line:#2a2a2a;--chip:#232323;
--bar1:#5c5c5c;--bar2:#8a8a8a;--bar3:#b5b5b5;--sel:#7aa7ff;--selbg:#16213a;--ok:#6fd38f;--okbg:#14301e;--bad:#ff8f8f;--badbg:#3a1616;--warn:#f0c062;--warnbg:#352812;color-scheme:dark}
*{box-sizing:border-box}html,body{margin:0}body{background:var(--bg);color:var(--ink);font:13px/1.55 var(--mono)}
a{color:inherit}button{font:inherit;color:inherit;background:none;border:0;cursor:pointer;padding:0}
button:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--sel);outline-offset:1px}
.wrap{padding:16px max(16px,env(safe-area-inset-left,0px)) 80px}
.crumb{color:var(--mute);font-size:13px}.crumb b{color:var(--ink);font-weight:500}
h1{font:500 30px/1.2 var(--mono);margin:10px 0 12px;letter-spacing:-.01em;word-break:break-all}
.meta{display:flex;flex-wrap:wrap;gap:0;color:var(--mute);font-size:12.5px}.meta span+span:before{content:"|";margin:0 10px;color:var(--line)}
.path{color:var(--mute);font-size:11.5px;margin:6px 0 18px;word-break:break-all}
.card{border:1px solid var(--line)}.sec{padding:14px 18px;border-top:1px solid var(--line)}.sec:first-child{border-top:0}
.cmd{font-size:12.5px;color:var(--mute);overflow-x:auto;white-space:nowrap}.cmd b{color:#6d28d9;font-weight:500}
.sec h3{font:500 14px var(--mono);margin:0 0 8px;display:flex;justify-content:space-between}.sec h3 small{color:var(--mute);font-weight:400;font-size:12px}
.kv{display:flex;justify-content:space-between;color:var(--mute);font-size:12.5px;padding:2px 0}.kv b{color:var(--ink);font-weight:400}
.bar{display:flex;height:30px;margin:4px 0 8px}.bar div{min-width:1px}.leg{display:flex;gap:14px;flex-wrap:wrap;color:var(--mute);font-size:11.5px}
.leg i{display:inline-block;width:9px;height:9px;margin-right:5px;vertical-align:-1px}
.tabs{display:flex;gap:4px;border:1px solid var(--line);border-bottom:0;margin-top:22px;overflow-x:auto}.tabs button{padding:12px 16px;color:var(--mute);border-bottom:2px solid transparent;white-space:nowrap}
.tabs button.on{color:var(--ink);border-bottom-color:var(--ink);font-weight:500}
.panel{border:1px solid var(--line)}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(320px,0.82fr)}.layout.solo{grid-template-columns:1fr}
.tr-head{padding:16px 24px 6px;display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap}.tr-head h3{margin:0;font:500 14px var(--mono)}
.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:11.5px;color:var(--mute)}.tools input{font:12px var(--mono);border:1px solid var(--line);background:var(--bg);color:var(--ink);padding:4px 8px;width:180px}
.tools button{border:1px solid var(--line);padding:3px 8px}
.sbar{display:flex;height:24px;margin:10px 24px 14px}.sbar div{cursor:pointer;min-width:1px}.sbar div:hover{opacity:.7}.sbar .cur{outline:2px solid var(--sel);outline-offset:-2px}
.step{padding:14px 24px;border-left:3px solid transparent;cursor:pointer}.step:nth-child(even){background:var(--alt)}
.step.sel{border-left-color:var(--sel);background:var(--selbg)}
.sh{display:flex;gap:14px;flex-wrap:wrap;color:var(--mute);font-size:12px;margin-bottom:8px}.sh .src{color:var(--ink)}
.msg{white-space:pre-wrap;word-break:break-word;margin:6px 0}.msg.clip{max-height:9.3em;overflow:hidden;position:relative}
.msg.clip:after{content:"…";position:absolute;right:0;bottom:0;background:inherit}
.row{display:flex;gap:10px;align-items:baseline;margin:8px 0;font-size:12.5px}.row .k{font-weight:600;font-size:11.5px;letter-spacing:.03em;flex:none}
.chip{background:var(--chip);padding:1px 6px;color:var(--mute);font-size:12px;word-break:break-word}
.chev{margin-left:auto;color:var(--faint);flex:none}
pre{font:12px/1.5 var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--alt);border:1px solid var(--line);padding:10px 12px;margin:6px 0;max-height:520px;overflow:auto}
.step:nth-child(even) pre{background:var(--bg)}
.lab{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--mute);margin:12px 0 2px}
.obs img{max-width:100%;display:block;margin:8px 0;border:1px solid var(--line)}
.fail{color:var(--bad)}.pass{color:var(--ok)}
.side{border-left:1px solid var(--line);position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:16px 18px}
.side video{width:100%;display:block;background:#000}.side .vctl{font-size:11.5px;color:var(--mute);margin:6px 0 14px}
.stabs{display:flex;gap:2px;border-bottom:1px solid var(--line);margin:6px 0 10px;flex-wrap:wrap}.stabs button{padding:6px 9px;color:var(--mute);border-bottom:2px solid transparent;font-size:12px}
.stabs button.on{color:var(--ink);border-bottom-color:var(--ink)}
.wl div{white-space:pre-wrap;word-break:break-word;padding:0 6px;font-size:12px}.wl .add{background:var(--okbg);color:var(--ok)}.wl .del{background:var(--badbg);color:var(--bad);text-decoration:line-through}
.grp{color:var(--mute);font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;margin:8px 0 2px 6px}
.ps{display:grid;grid-template-columns:30px 1fr auto;gap:8px;padding:5px 6px;font-size:12px}.ps.active{background:var(--selbg)}
.st-done{color:var(--ok)}.st-active{color:var(--sel)}.st-failed,.st-blocked{color:var(--bad)}.st-pending,.st-skipped{color:var(--faint)}
.gl{display:flex;gap:8px;font-size:12px;padding:2px 0}.note{color:var(--mute);font-size:11.5px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{color:var(--mute);font-weight:500}
.tabbody{padding:16px 24px}
.layout.three{grid-template-columns:minmax(0,1fr) minmax(300px,.75fr) minmax(280px,.62fr)}
.chead{font-size:12px;margin:0 0 6px}.chead b{font-weight:600}
.tree{border:1px solid var(--line);max-height:58vh;overflow:auto;padding:4px 0;font-size:12px}
.codecol .tree{max-height:calc(100vh - 230px)}
.cd,.cf{white-space:nowrap;padding:1px 8px 1px 6px;display:flex;gap:6px;align-items:baseline}
.cd{color:var(--mute)}.cd.hot{color:var(--ink);font-weight:600}.cd.unused{color:var(--faint)}
.cf{cursor:pointer}.cf.unused,.cf.used{color:var(--faint)}.cf.seen{color:var(--mute)}.cf.seen:before{content:"·";margin-right:-2px}
.cf.hot{color:var(--ink);background:color-mix(in srgb,var(--sel) calc(var(--h) * 100%),transparent)}
.cf.hot.rd{background:color-mix(in srgb,var(--warn) calc(var(--h) * 100%),transparent)}
.cf.pick{outline:1px solid var(--sel);outline-offset:-1px}
.cn{margin-left:auto;color:var(--mute);font-size:11px}.cf.hot .cn{color:var(--ink)}
.new{font-size:10px;letter-spacing:.04em;color:var(--ok);border:1px solid var(--ok);padding:0 3px}
.fl{font-size:12px;padding:1px 6px}.fl .note{margin-left:6px}
.codecol h4{font:500 13px var(--mono);margin:0 0 8px}
@media (max-width:1000px){.layout,.layout.three{grid-template-columns:1fr}.side{position:static;max-height:none;border-left:0;border-top:1px solid var(--line)}h1{font-size:22px}.step{padding:12px 14px}.tr-head,.tabbody{padding-left:14px;padding-right:14px}.sbar{margin:10px 14px}}
</style></head><body><div class="wrap">
<div class="crumb" id="crumb"></div><h1 id="title"></h1><div class="meta" id="meta"></div><div class="path" id="path"></div>
<div class="card" id="summary"></div>
<div class="tabs" role="tablist" id="tabs"></div>
<div class="panel" id="body"></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),T=D.trajectory,R=D.result||{},S=T.steps||[];
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const k=n=>n==null?'':n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(n);
const usd=c=>c==null?'':'$'+(c>=0.01?c.toFixed(2):c.toFixed(4));
const ms=t=>Date.parse(t);const dt=s=>s==null||isNaN(s)?'':s<1?Math.round(s*1000)+'ms':s<60?(s<10?s.toFixed(1):Math.round(s))+'s':`${Math.floor(s/60)}m ${Math.round(s%60)}s`;
const txt=c=>c==null?'':typeof c==='string'?c:Array.isArray(c)?c.filter(p=>p.type==='text').map(p=>p.text).join('\n'):JSON.stringify(c,null,1);
const imgs=c=>Array.isArray(c)?c.filter(p=>p.type==='image'&&p.source).map(p=>'agent/'+p.source.path):[];
const argChip=a=>{const e=Object.entries(a||{});if(!e.length)return '';const [kk,v]=e[0];let s=typeof v==='string'?JSON.stringify(v):Array.isArray(v)?`${v.length} items`:JSON.stringify(v);if(s.length>110)s=s.slice(0,107)+'..."';return `<span class="chip">${esc(kk)}: ${esc(s)}${e.length>1?` +${e.length-1}`:''}</span>`};
const hasState=S.some(s=>s.extra&&s.extra.kitchen);
// the code map (chefbot runs recorded under codemap.py): which repo files and functions each step ran
const CODE=(T.extra||{}).repo_code,FUNCS=CODE?CODE.funcs:[];let codeAll=false,codeFile=null;
const usedRun=new Set();
const perStep=S.map(s=>{const c=(s.extra||{}).repo_code;if(!c)return null;const files={};
  Object.entries(c.calls||{}).forEach(([f,n])=>{const fn=FUNCS[+f];if(!fn)return;const e=files[fn[0]]=files[fn[0]]||{n:0,fns:[],read:0};e.n+=n;e.fns.push([fn[1],fn[2],n])});
  Object.entries(c.reads||{}).forEach(([f,n])=>{const e=files[f]=files[f]||{n:0,fns:[],read:0};e.read+=n});
  Object.keys(files).forEach(f=>usedRun.add(f));return {files,labels:c.labels||[]}});
function treeOf(files){const root={d:{},f:[]};files.forEach(p=>{const parts=p.split('/');let n=root;parts.slice(0,-1).forEach(x=>{n=n.d[x]=n.d[x]||{d:{},f:[]}});n.f.push(p)});return root}
const TREE=CODE?treeOf([...new Set([...CODE.files,...usedRun])].sort()):null;
const allFiles=n=>[...n.f,...Object.values(n.d).flatMap(allFiles)];
const wideCode=()=>!!CODE&&matchMedia('(min-width:1300px)').matches;
const t0=S.length&&S[0].timestamp?ms(S[0].timestamp):null;
// header, like harbor's trial page
const ag=T.agent||{},cfg=D.config||{},ai=R.agent_info||{};
$('crumb').innerHTML=`Jobs &nbsp;›&nbsp; ${esc(D.job)} &nbsp;›&nbsp; ${esc(R.task_name||'')} &nbsp;›&nbsp; <b>${esc(D.trial)}</b>`;
$('title').textContent=D.trial;
$('meta').innerHTML=[R.source,R.task_name,`${ag.name||ai.name||''}@${ag.version||ai.version||''}`,ag.model_name].filter(Boolean).map(x=>`<span>${esc(x)}</span>`).join('');
$('path').textContent=D.path;
const ar=R.agent_result||{},rw=((R.verifier_result||{}).rewards||{}).reward;
const cachedIn=ar.n_cache_tokens||0,inTok=ar.n_input_tokens||0,outTok=ar.n_output_tokens||0,unc=Math.max(0,inTok-cachedIn);
const ph=[['Env Setup',R.environment_setup,'var(--bar1)'],['Agent Setup',R.agent_setup,'var(--bar2)'],['Agent Execution',R.agent_execution,'var(--bar3)'],['Verifier',R.verifier,'var(--ink)']].map(([n,p,c])=>[n,p?Math.max(0,(ms(p.finished_at)-ms(p.started_at))/1000):0,c]).filter(x=>x[1]>0);
const total=(ms(R.finished_at)-ms(R.started_at))/1000;
$('summary').innerHTML=`<div class="sec cmd"><b>harbor</b> run ${R.source?'-d '+esc(R.source)+' ':''}-t ${esc(R.task_name||'')} -a ${esc(ag.name||'')} -m ${esc(ag.model_name||'')}</div>
<div class="sec"><h3>Outcome<small>${R.started_at?esc(new Date(R.started_at).toLocaleString()):''}</small></h3><div class="kv">Reward<b>${rw!=null?Number(rw).toFixed(2):'n/a'}</b></div><div class="kv">Cost<b>${usd(ar.cost_usd)}</b></div>${ar.metadata?Object.entries(ar.metadata).map(([a,b])=>`<div class="kv">${esc(a.replace(/_s$/,'').replace(/_/g,' '))}<b>${esc(a==='sim_s'?dt(b):b)}</b></div>`).join(''):''}</div>
<div class="sec"><h3>Tokens</h3><div class="bar"><div style="flex:${cachedIn};background:var(--bar1)"></div><div style="flex:${unc};background:var(--bar2)"></div><div style="flex:${outTok};background:var(--bar3)"></div></div><div class="leg"><span><i style="background:var(--bar1)"></i>Cached Input</span><span><i style="background:var(--bar2)"></i>Uncached Input</span><span><i style="background:var(--bar3)"></i>Output</span><span style="margin-left:auto">${(inTok+outTok).toLocaleString()} tokens</span></div></div>
<div class="sec"><h3>Timing</h3><div class="bar">${ph.map(([n,s,c])=>`<div title="${n} ${dt(s)}" style="flex:${s};background:${c}"></div>`).join('')}</div><div class="leg">${ph.map(([n,s,c])=>`<span><i style="background:${c}"></i>${n}</span>`).join('')}<span style="margin-left:auto">${dt(total)}</span></div></div>`;
// tabs
const TABS=[['traj','Trajectory'],...(D.video?[['rec','Recording']]:[]),['agent','Agent'],['ver','Verifier'],['art','Artifacts'],['cfg','Config']];
let tab='traj';
function drawTabs(){$('tabs').innerHTML=TABS.map(([id,l])=>`<button role="tab" class="${tab===id?'on':''}" data-t="${id}">${l}</button>`).join('');}
$('tabs').onclick=e=>{const b=e.target.closest('[data-t]');if(b){tab=b.dataset.t;drawTabs();drawBody()}};
// trajectory
let sel=Math.max(0,S.findIndex(s=>s.extra&&s.extra.turn===1)),open=new Set(),q='',side=(T.extra||{}).repo_code&&!matchMedia('(min-width:1300px)').matches?'code':'kitchen',follow=true;
const shade=s=>s.source==='system'?'var(--bar1)':s.source==='user'?'var(--bar2)':(s.observation&&s.observation.results||[]).some(r=>/^FAILED/.test(txt(r.content)))?'var(--bad)':'var(--bar3)';
const dur=i=>{if(!S[i+1]||!S[i].timestamp)return 1;return Math.max(.2,(ms(S[i+1].timestamp)-ms(S[i].timestamp))/1000)};
function stepHead(s,i){
  const m=s.metrics||{},prev=i?S[i-1]:null,d=prev&&s.timestamp&&prev.timestamp?(ms(s.timestamp)-ms(prev.timestamp))/1000:null,x=s.extra||{};
  return `<div class="sh"><span>#${s.step_id}</span>${d!=null?`<span>+${dt(d)}</span>`:''}${t0&&s.timestamp?`<span>${dt((ms(s.timestamp)-t0)/1000)}</span>`:''}<span class="src">${s.source==='agent'?esc(ag.name||'agent'):esc(s.source)}</span>${s.model_name?`<span>${esc(s.model_name)}</span>`:''}${m.cost_usd!=null?`<span>${usd(m.cost_usd)}</span>`:''}${m.prompt_tokens!=null?`<span>in ${k(m.prompt_tokens)}</span>`:''}${m.cached_tokens?`<span>cache ${k(m.cached_tokens)}</span>`:''}${m.completion_tokens!=null?`<span>out ${k(m.completion_tokens)}</span>`:''}${x.turn!=null?`<span>turn ${x.turn}</span>`:''}${x.sim_s!=null?`<span>sim ${dt(x.sim_s)}</span>`:''}${x.active_step?`<span>${esc(x.active_step)}</span>`:''}${perStep[i]?`<span title="repo files this step ran">code ${Object.keys(perStep[i].files).length} files</span>`:''}</div>`;
}
function stepBody(s,i){
  const o=open.has(i),msg=txt(s.message),res=(s.observation&&s.observation.results)||[];
  let h=msg?`<div class="msg ${!o&&msg.split('\n').length>6||!o&&msg.length>600?'clip':''}">${esc(msg)}</div>`:'';
  if(s.reasoning_content&&s.reasoning_content.trim()!==msg.trim())h+=`<div class="row"><span class="k">REASONING</span><span>${esc(o?s.reasoning_content:s.reasoning_content.slice(0,200))}</span></div>`;
  (s.tool_calls||[]).forEach(c=>{const r=res.find(r=>r.source_call_id===c.tool_call_id),t=r?txt(r.content):'',bad=/^FAILED/.test(t);
    h+=`<div class="row"><span class="k">${esc(c.function_name)}</span>${argChip(c.arguments)}${r?`<span class="${bad?'fail':'note'}" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0">→ ${esc(t.split('\n')[0].slice(0,90))}</span>`:''}<span class="chev">${o?'▴':'▾'}</span></div>`;
    if(o){h+=`<div class="lab">arguments</div><pre>${esc(JSON.stringify(c.arguments,null,1))}</pre>`;if(r)h+=`<div class="lab">observation</div><div class="obs"><pre>${esc(t)}</pre>${imgs(r.content).map(u=>`<img loading="lazy" src="${esc(u)}" alt="the robot's view at the end of this step">`).join('')}</div>`}});
  res.filter(r=>!r.source_call_id||!(s.tool_calls||[]).some(c=>c.tool_call_id===r.source_call_id)).forEach(r=>{h+=`<div class="lab">observation</div><pre>${esc(txt(r.content))}</pre>`});
  if(o&&s.extra){const x={...s.extra};['kitchen','plan','task_state','success_check','world_diff','pose','checks'].forEach(f=>delete x[f]);if(Object.keys(x).length)h+=`<details><summary class="note">extra</summary><pre>${esc(JSON.stringify(x,null,1))}</pre></details>`}
  if(!s.tool_calls&&msg&&(msg.length>600||msg.split('\n').length>6))h+=`<div class="row"><span class="note">${o?'show less':'show all'}</span><span class="chev">${o?'▴':'▾'}</span></div>`;
  return h;
}
const match=s=>!q||[txt(s.message),(s.tool_calls||[]).map(c=>c.function_name+' '+JSON.stringify(c.arguments)).join(' '),((s.observation||{}).results||[]).map(r=>txt(r.content)).join(' ')].join(' ').toLowerCase().includes(q);
function drawTraj(){
  const tot=S.reduce((a,s)=>a+((s.metrics||{}).cost_usd||0),0);
  return `<div class="tr-head"><div><h3>Trajectory</h3><div class="note">${S.length} steps / ${usd(tot)} total</div></div><div class="tools"><input type="search" id="q" placeholder="filter steps" value="${esc(q)}" aria-label="filter steps"><button id="xall">${open.size?'collapse all':'expand all'}</button><button id="nbad" title="next failed step (f)">next failure</button><span>← → step · f failure</span></div></div>
  <div class="sbar" id="sbar">${S.map((s,i)=>`<div data-i="${i}" class="${i===sel?'cur':''}" title="#${s.step_id} ${esc(s.source)}${(s.tool_calls||[])[0]?' '+esc(s.tool_calls[0].function_name):''}" style="flex:${dur(i)};background:${shade(s)}"></div>`).join('')}</div>
  <div id="steps">${S.map((s,i)=>match(s)?`<div class="step ${i===sel?'sel':''}" data-i="${i}" id="s${s.step_id}" tabindex="0">${stepHead(s,i)}${stepBody(s,i)}</div>`:'').join('')}</div>`;
}
// the state panel (steps with extra.kitchen: chefbot)
function stateAt(i){for(let j=i;j>=0;j--)if(S[j].extra&&S[j].extra.kitchen)return S[j];return null}
function kitchenV(x){
  const w=x.kitchen||[],diff=x.world_diff||[],add=new Set(diff.filter(d=>d[0]==='+').map(d=>d.slice(2))),gone=diff.filter(d=>d[0]==='-').map(d=>d.slice(2));
  const G=[['robot',l=>l.startsWith('held:')],['fixtures',l=>/^(burner|fridge|cabinet|toaster|microwave|oven|sink|dishwasher|stove|drawer|faucet)/.test(l)],['cooking',l=>/cook state|stirred|beaten|of heat/.test(l)],['objects',()=>true]];
  const seen=new Set();let h='<div class="wl">';G.forEach(([g,f])=>{const ls=w.filter(l=>!seen.has(l)&&f(l));ls.forEach(l=>seen.add(l));if(ls.length)h+=`<div class="grp">${g}</div>`+ls.map(l=>`<div class="${add.has(l)?'add':''}">${add.has(l)?'+ ':''}${esc(l)}</div>`).join('')});
  if(gone.length)h+='<div class="grp">gone this step</div>'+gone.map(l=>`<div class="del">${esc(l)}</div>`).join('');
  return h+'</div><p class="note">The true kitchen after this step. Green: changed in this step. A timer in brackets is its value when that line last changed.</p>';
}
function planV(x){const p=x.plan||[];return p.length?p.map(s=>`<div class="ps ${s.status==='active'?'active':''}"><span>${esc(s.id)}</span><span>${esc(s.goal)}<div class="note">done when: ${esc(s.done_when||'')}</div>${s.deadline?`<div class="fail note">deadline: ${esc(s.deadline)}</div>`:''}</span><span class="st-${esc(s.status)}">${esc(s.status)}</span></div>`).join(''):'<p class="note">No plan yet.</p>'}
function goalV(x){const g=x.success_check;if(!g)return '<p class="note">No success check.</p>';const L=(p,m,want)=>{const ok=want?m.length>0:!m.length;return `<div class="gl"><span class="${ok?'pass':'fail'}">${ok?'✓':'✗'}</span><span>${esc(p)}<div class="note">${esc(m.join(' · '))}</div></span></div>`};
  return `<p class="${g.success?'pass':'fail'}">${g.success?'would pass now':'would fail now'} <span class="note">(the verifier's check on this kitchen; the agent never sees it)</span></p><div class="lab">require</div>${g.require.map(([p,m])=>L(p,m,true)).join('')}<div class="lab">forbid</div>${g.forbid.map(([p,m])=>L(p,m,false)).join('')}`}
function codeV(i){
  const cur=perStep[i],files=cur?cur.files:{},before=new Set();for(let j=0;j<i;j++)if(perStep[j])Object.keys(perStep[j].files).forEach(f=>before.add(f));
  const vals=Object.values(files).map(e=>e.n+e.read),max=Math.max(1,...vals),heat=n=>(0.16+0.6*Math.log(1+n)/Math.log(1+max)).toFixed(2);
  const fresh=Object.keys(files).filter(f=>!before.has(f));
  let h=`<div class="chead">${cur?`<b>#${S[i].step_id}</b> ${esc(cur.labels.join(' + '))}<div class="note">ran ${Object.values(files).reduce((a,e)=>a+e.fns.length,0)} functions in ${Object.values(files).filter(e=>e.n).length} files${Object.values(files).some(e=>e.read)?`, read ${Object.values(files).filter(e=>e.read).length} files`:''}${fresh.length&&i?`, ${fresh.length} for the first time`:''}</div>`:`<span class="note">No code recorded for step #${S[i].step_id}.${CODE.stages&&!CODE.stages.includes(1)?' The code map covers the robot run (stage 3: planning and the executor turns); the recipe search and the kitchen mapping before it were not recorded.':''}</span>`}</div>
  <div class="tools" style="margin-bottom:6px"><button id="call">${codeAll?'only files this run used':'whole repo'}</button><span><i style="display:inline-block;width:9px;height:9px;background:color-mix(in srgb,var(--sel) 60%,transparent)"></i> ran</span><span><i style="display:inline-block;width:9px;height:9px;background:color-mix(in srgb,var(--warn) 60%,transparent)"></i> read</span><span>· earlier</span></div><div class="tree" id="tree">`;
  const rec=(node,depth)=>{let o='';
    Object.keys(node.d).sort().forEach(name=>{const sub=node.d[name],fs=allFiles(sub),used=fs.some(f=>usedRun.has(f)),hot=fs.filter(f=>files[f]),n=hot.reduce((a,f)=>a+files[f].n+files[f].read,0),op=codeAll||used;
      o+=`<div class="cd ${hot.length?'hot':''} ${used?'':'unused'}" style="padding-left:${depth*12+6}px"><span>${op?'▾':'▸'} ${esc(name)}/</span>${op?'':`<span class="note">${fs.length}</span>`}${hot.length?`<span class="cn">${hot.length} files</span>`:''}</div>`;if(op)o+=rec(sub,depth+1)});
    let hidden=0;node.f.forEach(f=>{const e=files[f];if(!codeAll&&!usedRun.has(f)){hidden++;return}const cls=e?'hot'+(e.n?'':' rd'):before.has(f)?'seen':usedRun.has(f)?'used':'unused';
      o+=`<div class="cf ${cls} ${codeFile===f?'pick':''}" data-f="${esc(f)}" style="padding-left:${depth*12+16}px${e?';--h:'+heat(e.n+e.read):''}"><span>${esc(f.split('/').pop())}</span>${e&&!before.has(f)&&i?'<span class="new">NEW</span>':''}${e?`<span class="cn">${e.n?e.n.toLocaleString()+' calls':''}${e.read?(e.n?' · ':'')+'read':''}</span>`:''}</div>`});
    if(hidden)o+=`<div class="cd unused" style="padding-left:${depth*12+16}px"><span class="note">+${hidden} files not used in this run</span></div>`;return o};
  h+=rec(TREE,0)+'</div>';
  const list=Object.entries(files).filter(([f])=>!codeFile||f===codeFile).sort((a,b)=>(b[1].n+b[1].read)-(a[1].n+a[1].read));
  if(list.length){h+=`<div class="lab">${codeFile?esc(codeFile):'functions this step called'}${codeFile?' <button class="note" id="cclear">(all files)</button>':''}</div>`;
    list.forEach(([f,e])=>{h+=`<div class="fl"><b>${esc(f)}</b>${e.read?'<span class="note">read '+e.read+'x</span>':''}</div>`+e.fns.sort((a,b)=>b[2]-a[2]).map(([n,l,c])=>`<div class="fl" style="padding-left:18px">${esc(n)}<span class="note">:${l} ×${c}</span></div>`).join('')})}
  return h;
}
function drawCode(el){if(!el)return;const t=el.querySelector('#tree'),y=t?t.scrollTop:0;el.innerHTML=(el.id==='codecol'?'<h4>Repo code</h4>':'')+codeV(sel);const n=el.querySelector('#tree');if(n){n.scrollTop=y;const first=n.querySelector('.cf.hot');if(first&&follow){const r=first.offsetTop-n.offsetTop;if(r<n.scrollTop||r>n.scrollTop+n.clientHeight-20)n.scrollTop=Math.max(0,r-40)}}}
const SIDE=[['kitchen','Kitchen',kitchenV],['saw','Agent saw',x=>x.task_state?`<p class="note">The TASK STATE the agent was sent before this step: its belief, to set against the true kitchen.</p><pre>${esc(x.task_state)}</pre>`:'<p class="note">No LLM call.</p>'],['plan','Plan',planV],['goal','Success check',goalV]];
function sideTabs(){return CODE&&!wideCode()?[['code','Code',null],...SIDE]:SIDE}
function drawSide(){
  drawCode($('codecol'));
  const el=$('sidestate');if(!el)return;const st=stateAt(sel);
  if(side==='code'&&!wideCode()&&CODE){el.innerHTML=`<div class="stabs" role="tablist">${sideTabs().map(([id,l])=>`<button role="tab" data-s="${id}" class="${side===id?'on':''}">${l}</button>`).join('')}</div><div id="codeside"></div>`;drawCode($('codeside'));return}
  if(side==='code')side='kitchen';
  if(!st){el.innerHTML=(CODE&&!wideCode()?`<div class="stabs" role="tablist">${sideTabs().map(([id,l])=>`<button role="tab" data-s="${id}" class="${side===id?'on':''}">${l}</button>`).join('')}</div>`:'')+'<p class="note">The kitchen has not been touched yet at this step: the robot starts after the planning steps. The kitchen at the start:</p><pre>'+esc(((T.extra||{}).world_start||[]).join('\n'))+'</pre>';return}
  const x=st.extra;el.innerHTML=`<div class="lab">state after #${st.step_id}${x.turn!=null?' · turn '+x.turn:''}${x.sim_s!=null?' · sim '+dt(x.sim_s):''}</div><div class="stabs" role="tablist">${sideTabs().map(([id,l])=>`<button role="tab" data-s="${id}" class="${side===id?'on':''}">${l}</button>`).join('')}</div>${(SIDE.find(t=>t[0]===side)||SIDE[0])[2](x)}`;
}
function seek(){const v=$('vid');if(!v||!follow)return;const st=stateAt(sel);const s=st&&st.extra.video_s;if(s!=null&&Math.abs(v.currentTime-s)>0.05)v.currentTime=s}
function drawBody(){
  const b=$('body');
  if(tab==='traj'){
    b.innerHTML=`<div class="layout ${hasState||D.video?'':'solo'} ${wideCode()?'three':''}"><div id="trajcol">${drawTraj()}</div>${hasState||D.video?`<div class="side">${D.video?`<video id="vid" controls playsinline preload="metadata" src="${esc(D.video)}"></video><div class="vctl"><label><input type="checkbox" id="follow" ${follow?'checked':''}> the video follows the selected step, and the step follows the video</label></div>`:''}<div id="sidestate"></div></div>`:''}${wideCode()?'<div class="side codecol" id="codecol"></div>':''}</div>`;
    wireTraj();const lay=b.querySelector('.layout');lay.addEventListener('click',e=>{if(!e.target.closest('#codecol,#codeside'))return;
    if(e.target.closest('#call')){codeAll=!codeAll;drawSide();return}if(e.target.closest('#cclear')){codeFile=null;drawSide();return}
    const f=e.target.closest('.cf');if(f){codeFile=codeFile===f.dataset.f?null:f.dataset.f;drawSide()}});
    drawSide();const v=$('vid');
    if(v){v.addEventListener('loadedmetadata',seek,{once:true});v.addEventListener('timeupdate',()=>{if(!follow||v.paused)return;let best=-1;S.forEach((s,i)=>{const x=s.extra||{};if(x.video_s!=null&&x.video_s<=v.currentTime+0.01)best=i});if(best>=0&&best!==sel){sel=best;redrawSteps(true)}});
      $('follow').onchange=e=>{follow=e.target.checked}}
    return}
  let h='<div class="tabbody">';
  if(tab==='rec')h+=`<video controls playsinline preload="metadata" src="${esc(D.video)}" style="width:100%;max-width:1100px;background:#000"></video><div class="kv" style="max-width:420px">Path<b>${esc(D.video)}</b></div>`;
  if(tab==='agent'){h+=`<table>${Object.entries(ag).filter(([a])=>a!=='tool_definitions'&&a!=='extra').map(([a,v])=>`<tr><th>${esc(a)}</th><td>${esc(v)}</td></tr>`).join('')}</table>`;
    if(ag.tool_definitions)h+=`<div class="lab">tools (${ag.tool_definitions.length})</div><table>${ag.tool_definitions.map(t=>{const f=t.function||t;return `<tr><td>${esc(f.name)}</td><td class="note">${esc(f.description||'')}</td></tr>`}).join('')}</table>`;
    if(ag.extra)h+=`<div class="lab">extra</div><pre>${esc(JSON.stringify(ag.extra,null,1))}</pre>`;
    if(T.final_metrics)h+=`<div class="lab">final metrics</div><pre>${esc(JSON.stringify(T.final_metrics,null,1))}</pre>`}
  if(tab==='ver')h+=Object.entries(D.verifier).filter(([a,v])=>v!=null).map(([a,v])=>`<div class="lab">${esc(a)}</div><pre>${esc(v)}</pre>`).join('')||'<p class="note">No verifier output.</p>';
  if(tab==='art')h+=Object.entries(D.artifacts).map(([a,v])=>`<div class="lab">${esc(a)}</div><pre>${esc(v)}</pre>`).join('')||'<p class="note">No artifacts.</p>';
  if(tab==='cfg')h+=`<pre>${esc(JSON.stringify(D.config,null,1))}</pre>`;
  b.innerHTML=h+'</div>';
}
function redrawSteps(fromVideo){
  const c=$('trajcol');if(!c)return;const y=window.scrollY;c.innerHTML=drawTraj();wireTraj();drawSide();if(!fromVideo)seek();
  const el=document.querySelector('.step.sel');if(el){const r=el.getBoundingClientRect();if(r.top<0||r.top>innerHeight-80)el.scrollIntoView({block:'center'})}
  try{history.replaceState(null,'','#'+S[sel].step_id)}catch(e){}
}
function select(i){sel=Math.max(0,Math.min(S.length-1,i));redrawSteps()}
function wireTraj(){
  const qi=$('q');if(qi){qi.oninput=e=>{q=e.target.value.toLowerCase();const p=qi.selectionStart;redrawSteps(true);const n=$('q');n.focus();n.setSelectionRange(p,p)}}
  $('xall').onclick=()=>{if(open.size)open.clear();else S.forEach((s,i)=>open.add(i));redrawSteps(true)};
  $('nbad').onclick=nextBad;
  $('sbar').onclick=e=>{const d=e.target.closest('[data-i]');if(d)select(+d.dataset.i)};
  $('steps').onclick=e=>{if(e.target.closest('pre,img,details,a'))return;const st=e.target.closest('.step');if(!st)return;const i=+st.dataset.i;
    if(i===sel||e.target.closest('.row')){open.has(i)?open.delete(i):open.add(i)}sel=i;redrawSteps()};
  document.querySelectorAll('.side [data-s]').forEach(b=>b.onclick=()=>{side=b.dataset.s;drawSide()});
  const ss=$('sidestate');if(ss)ss.onclick=e=>{const b=e.target.closest('[data-s]');if(b){side=b.dataset.s;drawSide()}};
}
function nextBad(){const j=S.findIndex((s,i)=>i>sel&&shade(s)==='var(--bad)');if(j>=0){open.add(j);select(j)}}
document.addEventListener('keydown',e=>{if(tab!=='traj'||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
  if(e.key==='ArrowRight'||e.key==='j'){e.preventDefault();select(sel+1)}else if(e.key==='ArrowLeft'||e.key==='k'){e.preventDefault();select(sel-1)}else if(e.key==='f')nextBad();else if(e.key==='Enter'){open.has(sel)?open.delete(sel):open.add(sel);redrawSteps(true)}});
const hs=+(location.hash.slice(1));if(hs){const j=S.findIndex(s=>s.step_id===hs);if(j>=0)sel=j}
drawTabs();drawBody();
if(CODE){let w=wideCode();addEventListener('resize',()=>{if(wideCode()!==w){w=wideCode();if(tab==='traj')drawBody()}})}
</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trial", type=Path, help="a Harbor trial folder (<jobs>/<job>/<trial>)")
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args(argv)
    out = build(a.trial.resolve())
    print(f"page: {out}")
    if a.open:
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
