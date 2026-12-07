"""Static HTML replay of a saved run (result.json + trace.jsonl + handoffs). Clearly labeled REPLAY: it shows what
a recorded run found; it performs no search."""
from __future__ import annotations
import html
import json
from pathlib import Path

CSS = """body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f5f1;color:#1d1d1b}
@media (prefers-color-scheme:dark){body{background:#141413;color:#ecebe6}.card,table{background:#1d1d1b!important}}
.wrap{max-width:1100px;margin:auto;padding:16px}.replay{background:#f2c14e;color:#000;padding:6px 10px;border-radius:6px;font-weight:700}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0}
.pass{color:#2f7d4f}.fail{color:#b3261e;font-weight:700}.unknown{color:#a76b00;font-weight:700}
table{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px}td,th{border-bottom:1px solid #ddd;padding:4px;text-align:left;vertical-align:top}
code{font-size:12px}"""


def e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def write_report(run_dir: Path, out: Path | None = None) -> Path:
    res = json.loads((run_dir / "result.json").read_text())
    trace = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines() if l.strip()]
    handoffs = [json.loads(p.read_text()) for p in sorted(run_dir.glob("handoff_*.json"))]
    req = res["request"]
    recs = {r["candidate_id"]: r for r in res["recommendations"]}
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Recipe Agent Replay</title><style>{CSS}</style></head><body><div class='wrap'>",
             f"<p class='replay'>REPLAY of recorded run {e(res['run_id'])} ({e(res['started_at'])}). No new search was performed.</p>",
             f"<h1>{e(req['text'])}</h1>",
             "<p>" + " · ".join(f"<b>{e(c['id'])}</b> {e(c['force'])} {e(c['kind'])}: {e(c['value'])}" for c in req["constraints"]) + "</p>",
             f"<p>Kitchen {e(res['snapshot']['id'])}@v{e(res['snapshot']['version'])} · profile {e(res['profile']['name'])} · "
             f"strategy {e(res['strategy'])} · providers {e(res['providers'])} · <b>{e(res['status'])}</b> (stop: {e(res['stop_reason'])}) · "
             f"{e(res['metrics'])}</p>"]
    if res.get("scenario"):
        parts.append("<p class='replay' style='background:#d9cff5'>SIMULATED INPUTS (scenario testing; not the real kitchen "
                     "or robot): " + "; ".join(e(a) for v in res["scenario"].values() for a in v.get("assumptions", []))
                     + "</p>")
    if res.get("parent_run"):
        parts.append(f"<p>Recheck of run {e(res['parent_run'])}: same candidates, new inputs, no new search.</p>")
    for title, ids in (("Eligible under the supplied snapshot (passes modeled constraints)", res["shortlist"]),
                       ("Conditional", res["conditional"]), ("Excluded", res["excluded"])):
        parts.append(f"<h2>{title} ({len(ids)})</h2>")
        for cid in ids:
            r = recs[cid]
            dims = " ".join(f"<span class='{v}'>{k}:{v}</span>" for k, v in r["dimensions"].items())
            bl = "".join(f"<li><span class='{b['verdict']}'>{e(b['dimension'])}/{e(b['verdict'])}</span> {e(b['explanation'])} "
                         f"<i>→ {e(b['change_needed'])}</i></li>" for b in r["blockers"])
            parts.append(f"<div class='card'><b>{e(r['title'])}</b> [{e(r['label'])}] <a href='{e(r['url'])}'>{e(r['url'])}</a>"
                         f"<br>{dims}" + (f"<br>variant: {e(r['variant_changes'])}" if r["variant_changes"] else "")
                         + (f"<ul>{bl}</ul>" if bl else "") + "</div>")
    if res["next_steps"]:
        parts.append("<h2>Next steps</h2><ul>" + "".join(f"<li>{e(s)}</li>" for s in res["next_steps"]) + "</ul>")
    for h in handoffs:
        parts.append(f"<h2>Handoff: {e(h['recipe']['title'])} → {e(h['eligibility'])}</h2><p>{e(h['note'])}</p>"
                     f"<p>validation: <code>{e(h['validation'])}</code></p><table><tr><th>step</th><th>after</th><th>capability</th><th>text</th></tr>"
                     + "".join(f"<tr><td>{e(s['id'])}</td><td>{e(', '.join(s['depends_on']))}</td><td class='{s['capability']}'>"
                               f"{e(s['capability'])}</td><td>{e(s['text'])}</td></tr>" for s in h["steps"]) + "</table>")
    parts.append("<h2>Trace</h2><table><tr><th>#</th><th>stage</th><th>summary</th><th>constraints</th></tr>"
                 + "".join(f"<tr><td>{e(t['event_id'])}</td><td>{e(t['stage'])}</td><td>{e(t['summary'])}"
                           + (f" <span class='fail'>{e(t['error'])}</span>" if t.get("error") else "")
                           + f"</td><td>{e(', '.join(c for c in t['constraint_ids'] if c.startswith('c')))}</td></tr>" for t in trace)
                 + "</table></div></body></html>")
    out = out or run_dir / "replay.html"
    out.write_text("".join(parts))
    return out
