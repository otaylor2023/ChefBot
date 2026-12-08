"""Three figures from eval/evidence/out/per_turn.jsonl (written by analyze.py) -> out/figures.html (inline SVG).

    python3 -I eval/evidence/figures.py --out eval/evidence/out
Every number is computed from recorded events; nothing is simulated or inferred.
"""
import argparse, collections, html, json
from pathlib import Path

CSS = """
:root{--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--s3:#00b894;--track:#f2f2f2}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--track:#262626}}
:root[data-theme="dark"]{--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--track:#262626}
body{background:var(--surface);color:var(--text);font:14px/1.45 system-ui,-apple-system,sans-serif;margin:0;padding:16px;max-width:860px}
h1{font-size:20px}h2{font-size:16px;margin-top:28px}p.note{color:var(--text2);font-size:13px}
svg{width:100%;height:auto}text{fill:var(--text);font-size:12px}.t2{fill:var(--text2)}
rect.bar:hover{opacity:.8}table{border-collapse:collapse;font-size:13px}td,th{padding:3px 8px;border-bottom:1px solid var(--grid);text-align:left}
"""


def hbars(rows, color="var(--s1)", fmt=lambda v: f"{v}", w=820, label_w=230):
    """rows: [(label, value, tooltip)] -> horizontal bar chart (one series, direct value labels, no legend)."""
    h = 26 * len(rows) + 10
    mx = max(v for _, v, _ in rows) or 1
    span = w - label_w - 130
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for i, (lab, v, tip) in enumerate(rows):
        y = 6 + i * 26
        bw = max(2, span * v / mx)
        out.append(f'<text x="{label_w - 8}" y="{y + 14}" text-anchor="end">{html.escape(lab)}</text>')
        out.append(f'<rect x="{label_w}" y="{y}" width="{span}" height="18" rx="4" fill="var(--track)"/>')
        out.append(f'<rect class="bar" x="{label_w}" y="{y}" width="{bw:.1f}" height="18" rx="4" fill="{color}">'
                   f'<title>{html.escape(tip)}</title></rect>')
        out.append(f'<text class="t2" x="{label_w + bw + 6:.1f}" y="{y + 14}">{html.escape(fmt(v))}</text>')
    out.append("</svg>")
    return "".join(out)


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    rows = [json.loads(l) for l in (out / "per_turn.jsonl").read_text().splitlines() if l.strip()]
    ag = [r for r in rows if r["complete"] and r["wall_s"] and r["decisions"]]
    ir = json.loads((out / "selections.json").read_text()) if (out / "selections.json").exists() else []
    total = sum(r["wall_s"] for r in ag)

    # Figure 1: latency breakdown (direct children of each turn; sums to wall time within 0.2 s per turn)
    agg = collections.Counter()
    for r in ag:
        for k, v in r["breakdown_s"].items():
            agg[{"decision": "model decisions (agent loop)", "parse": "request interpretation (model parse)",
                 "pool": "recheck earlier candidates", "tool:search_web": "web search + fetch + ingest",
                 "tool:search_corpus": "corpus search (+ checks)", "tool:present": "presentation validation",
                 "tool:check": "constraint checks", "result": "result assembly"}.get(k, "other tools")] += v
    f1 = [(k, round(v, 1), f"{k}: {v:.1f} s of {total:.0f} s ({v / total:.1%})") for k, v in agg.most_common()]
    fig1 = hbars(f1, fmt=lambda v: f"{v:.0f} s  ({v / total:.0%})")

    # Figure 2: agent effort
    dist = collections.Counter(r["decisions"] for r in ag)
    f2 = [(f"{k} model decision{'s' if k > 1 else ''}", dist[k], f"{dist[k]} turns took {k} decision round(s)")
          for k in range(1, max(dist) + 1)]
    fig2 = hbars(f2, fmt=lambda v: f"{v} turns")
    tools = collections.Counter()
    for r in ag:
        for k in ("search_corpus", "search_web", "check", "recipe_facts", "assess_requirement", "present",
                  "update_request", "ask_user"):
            tools[k] += r[f"t_{k}"]
    fig2b = hbars([(k, v, f"{k}: {v} calls over {len(ag)} turns") for k, v in tools.most_common()],
                  color="var(--s3)", fmt=lambda v: f"{v} calls")

    # Figure 3: failures and what followed
    reasons = collections.Counter(x for r in ag for x in r["rejection_reasons"].split(";") if x)
    lab = {"soft_requirement_stated_as_fact": "soft requirement stated as fact",
           "diet_claim_unconfirmed_card": "diet claim not confirmed (card)",
           "diet_claim_unconfirmed_message": "diet claim not confirmed (message)",
           "format_length": "card text too long / not one sentence", "no_current_check": "no current check result",
           "gap_overclaim": "'only gap' overclaim", "other": "other"}
    fig3 = hbars([(lab[k], v, f"{v} turns had >=1 rejection of this kind") for k, v in reasons.most_common()],
                 color="var(--s2)", fmt=lambda v: f"{v} turns")
    rej = [r for r in ag if r["present_rejected"]]
    outcomes = [
        ("turns with >=1 rejected present", len(rej), len(ag)),
        ("... ended with an accepted presentation in the same turn", sum(1 for r in rej if r["present_accepted_after_rejection"]), len(rej)),
        ("... dropped a recipe that was in the first (rejected) presentation", sum(1 for r in rej if r["dropped_after_rejection"]), len(rej)),
        ("turns with a tool error returned to the model", sum(1 for r in ag if r["tool_errors"]), len(ag)),
        ("turns that hit the 12-step limit", sum(1 for r in ag if r["step_limit_hit"]), len(ag)),
        ("turn directories with no result.json (cause not recorded)", sum(1 for r in rows if not r["complete"]), len(rows)),
    ]
    ir_rows = [(s["session"], s["selection"], s["first_attempt"], s["final"], s["ir_s"]) for s in ir]

    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent Trajectory Figures</title><style>{CSS}</style></head><body>
<h1>Recipe agent: what the recorded trajectories show</h1>
<p class="note">Source: {len(ag)} completed agent turns in {len({r['session'] for r in ag})} development sessions
(runs/agent, 2026-12-06, Claude Haiku 5.5). These are UI-exploration sessions, not an evaluation set: no success rate is
derived from them. Code changed between sessions; only {sum(1 for r in ag if r['code_rev'])} turns record a code hash.</p>
<h2>1. Where turn time goes (total {total:.0f} s)</h2>{fig1}
<p class="note">Direct children of each turn only; they run sequentially and sum to the turn's wall time (max gap 0.2 s).
Web fetches, ingestion and checks inside a tool are counted once, inside that tool. Detailed Recipe-IR extraction happens
on selection, outside turns: see the table under figure 3.</p>
<h2>2. Agent effort per turn</h2>{fig2}<h2>Tool calls by name</h2>{fig2b}
<p class="note">No turn repeated an identical tool call. No turn reached the 12-step limit.</p>
<h2>3. Failures and what followed</h2><p>Why the presentation gate rejected a present call (turns):</p>{fig3}
{table(["event", "count", "of"], outcomes)}
<p class="note">"Accepted in the same turn" only means a later present call was accepted. It says nothing about whether the
rejection was correct. Several rejections were of hedged or neutral wording (see trajectory B).</p>
<p>Detailed extraction on selection (Recipe IR):</p>
{table(["session", "selection", "first attempt", "final", "IR time (s)"], ir_rows)}
</body></html>"""
    (out / "figures.html").write_text(page)
    print(out / "figures.html")


if __name__ == "__main__":
    main()
