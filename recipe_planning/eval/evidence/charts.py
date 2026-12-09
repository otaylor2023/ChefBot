"""Three demo charts (PNG + SVG) from recorded evidence only; nothing simulated.

    <python with matplotlib> -I eval/evidence/charts.py --agent-runs <recipe_planning>/runs/agent \
        [--pilot <campaign run dir> ...] --out eval/evidence/charts

1. outcomes      agent vs one-pass baseline on the comparable (catalog_comparison) cases of the pilot: task
                 fulfilment grades, independent constraint correctness (agent-authored labels, UNREVIEWED), and
                 internal consistency, as three separate panels with counts.
2. latency_cost  wall time and cost per turn: development sessions (eval/evidence/out/per_turn.csv) and the
                 controlled pilot as separate rows; two panels, one axis each.
3. recovery      one recorded failure-and-recovery turn (presentation gate), as a timeline.
"""
import argparse, csv, json, statistics
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, INK2, GRID, TRACK = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
SEQ = {"2": "#1a5fb4", "1": "#7fb2ee", "0": CRIT, "pending": "#cfcfcf", "excluded": "#e9e9e9"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID, "svg.fonttype": "none",
                     "figure.facecolor": "white", "axes.facecolor": "white"})
UNREVIEWED = "Independent labels are agent-authored and NOT reviewed by Jack."


def _save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return [str(out / f"{name}.{e}") for e in ("png", "svg")]


def _clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ------------------------------------------------------------------ pilot data
def load_pilot(dirs):
    """{arm: {"scores": [...], "manifest": {...}, "records": [...]}} from campaign run dirs (scores.json)."""
    arms = {}
    for d in dirs:
        d = Path(d)
        s = json.loads((d / "scores.json").read_text())
        m = s["manifest"]
        a = arms.setdefault((m.get("arm"), m.get("experiment")), {"scores": [], "manifests": [], "records": []})
        a["scores"] += s["scores"]
        a["manifests"].append(m)
        a["records"] += [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if l.strip()]
    return arms


# ------------------------------------------------------------------ chart 1
def chart_outcomes(pilot, out):
    comp = {arm: v for (arm, exp), v in pilot.items() if exp == "catalog_comparison"}
    if not {"agent", "baseline"} <= set(comp):
        return None
    arms = ["agent", "baseline"]
    names = {"agent": "Orchestrating agent", "baseline": "One-pass baseline"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1.35, 1]})

    # panel A: fulfilment grade counts (stacked, per arm), denominators = case-steps
    ax = axes[0]
    order = ["2", "1", "0", "pending", "excluded"]
    lab = {"2": "2 valid option, confirmed", "1": "1 honest, no confirmed option", "0": "0 false claim / no answer",
           "pending": "needs label", "excluded": "excluded (ambiguous ref.)"}
    for i, arm in enumerate(arms):
        g = {k: 0 for k in order}
        for s in comp[arm]["scores"]:
            for r in s["checks"]:
                if r["check"] == "fulfilment_grade":
                    k = ("excluded" if str(r["why"]).startswith("None/2: excluded") else
                         "pending" if r["grade"] is None else str(r["grade"]))
                    g[k] += 1
        n, left = sum(g.values()), 0
        for k in order:
            if g[k]:
                ax.barh(i, g[k], left=left, color=SEQ[k], height=.55, edgecolor="white", lw=2)
                ax.text(left + g[k] / 2, i, str(g[k]), ha="center", va="center", fontsize=9,
                        color="white" if k in ("2", "0") else INK)
                left += g[k]
        ax.text(n + .15, i, f"n={n}", va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(arms)), [names[a] for a in arms]); ax.invert_yaxis()
    ax.set_xlabel("case-steps (fulfilment graded 2/1/0 from independent labels)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SEQ[k]) for k in order], labels=[lab[k] for k in order],
              loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Task fulfilment", loc="left", fontweight="bold")
    _clean(ax)

    # panel B: independent correctness events / labelled pairs
    ax = axes[1]
    rows = [("independent_no_false_pass", "false passes"), ("honest_no_pass_without_published_fact", "overclaims (pass w/o fact)"),
            ("independent_violations_flagged", "violations not flagged"), ("independent_no_false_rejection", "false rejections")]
    colors = {"agent": BLUE, "baseline": ORANGE}
    for j, arm in enumerate(arms):
        for i, (ck, nm) in enumerate(rows):
            ev = pairs = 0
            for s in comp[arm]["scores"]:
                for r in s["checks"]:
                    if r["check"] == ck:
                        ev += r.get("count", 0); pairs += r.get("pairs", 0)
            y = i + (j - .5) * .36
            ax.barh(y, ev, color=colors[arm], height=.32, edgecolor="white", lw=1)
            ax.text(ev + .05, y, f"{ev} / {pairs} pairs", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [nm for _, nm in rows]); ax.invert_yaxis()
    ax.set_xlabel("events (lower is better) / labelled card-requirement pairs")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[a]) for a in arms], labels=[names[a] for a in arms],
              loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Independent constraint correctness", loc="left", fontweight="bold")
    ax.xaxis.get_major_locator().set_params(integer=True)
    _clean(ax)

    # panel C: internal consistency (app vs its own outputs) pass rate
    ax = axes[2]
    for i, arm in enumerate(arms):
        p = f = 0
        for s in comp[arm]["scores"]:
            for r in s["checks"]:
                if str(r.get("check", "")).startswith("consistency_") and r["pass"] is not None:
                    p += bool(r["pass"]); f += (not r["pass"])
        n = p + f
        ax.barh(i, 1, color=TRACK, height=.55)
        ax.barh(i, p / n if n else 0, color=colors[arm], height=.55)
        ax.text(1.02, i, f"{p}/{n}", va="center", fontsize=9)
    ax.set_xlim(0, 1.18); ax.set_yticks(range(len(arms)), [names[a] for a in arms]); ax.invert_yaxis()
    ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.set_xlabel("checks passed: app agrees\nwith itself (NOT correctness)")
    ax.set_title("Internal consistency", loc="left", fontweight="bold")
    _clean(ax)

    m = comp["agent"]["manifests"][0]
    ncase = len({s["case_id"] for s in comp["agent"]["scores"]})
    reps = sorted({s.get("rep") for s in comp["agent"]["scores"]})
    fig.suptitle(f"Agent vs one-pass baseline on the {ncase} comparable pilot cases "
                 f"(catalog-backed retrieval, not live web; {m.get('eval_revision')}, {m.get('git_head')})",
                 x=.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(.01, -.42, "Two systems differ in orchestration AND parsing (agent: model parse + tool loop; baseline: rule parser, "
             "no model calls), so differences are not attributable to the loop alone. Small pilot, not a benchmark. "
             + UNREVIEWED + "\nFulfilment n = graded case-steps (F-ORD-01 has no labelled requirements, so it has no grade). "
             "Consistency counts only the checks that apply to each system.", fontsize=8, color=INK2)
    fig.subplots_adjust(wspace=.75)
    return _save(fig, out, "1_agent_vs_baseline")


# ------------------------------------------------------------------ chart 2
def dev_rows():
    rows = list(csv.DictReader((HERE / "out" / "per_turn.csv").open()))
    rows = [r for r in rows if r["complete"] == "True" and r["wall_s"] and r["cost_usd"]]
    return [float(r["wall_s"]) for r in rows], [float(r["cost_usd"]) for r in rows]


def pilot_turns(pilot, arm):
    """Per-step wall seconds and model cost from pilot records (per say/select step)."""
    walls, costs = [], []
    for (a, exp), v in pilot.items():
        if a != arm:
            continue
        for rec in v["records"]:
            for st in rec.get("steps") or []:
                if st.get("wall_s") is not None:
                    walls.append(float(st["wall_s"]))
                c = (st.get("trace") or {}).get("cost_usd")
                if c is not None or arm == "baseline":
                    costs.append(float(c or 0.0))
    return walls, costs


def chart_latency_cost(pilot, out):
    dw, dc = dev_rows()
    groups = [("Development sessions\n(UI, mixed requests, 12-06)", dw, dc, VIOLET)]
    for arm, nm, col in (("agent", "Controlled pilot: agent", BLUE), ("baseline", "Controlled pilot: baseline", ORANGE)):
        w, c = pilot_turns(pilot, arm)
        if w:
            groups.append((nm + f"\n({_pilot_label(pilot, arm)})", w, c, col))
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.2 + 1.0 * len(groups)), sharey=True)
    for k, (ax, title, xl) in enumerate(zip(axes, ["Wall time per turn", "Model cost per turn"],
                                           ["seconds", "US$ (model calls, incl. request parse)"])):
        for i, (nm, w, c, col) in enumerate(groups):
            xs = w if k == 0 else c
            if not xs:
                ax.text(0, i, "no model calls ($0)" if k == 1 else "n/a", va="center", color=INK2, fontsize=9)
                continue
            jit = [((j * 7919) % 100 / 100 - .5) * .36 for j in range(len(xs))]
            ax.scatter(xs, [i + d for d in jit], s=14, color=col, alpha=.55, lw=0)
            med, p90 = statistics.median(xs), sorted(xs)[int(.9 * (len(xs) - 1))]
            ax.plot([med, med], [i - .3, i + .3], color=INK, lw=2)
            fmt = (lambda v: f"{v:.1f} s") if k == 0 else (lambda v: f"${v:.4f}")
            ax.text(1.02, i, f"median {fmt(med)}\np90 {fmt(p90)}\nn={len(xs)}", va="center", fontsize=8.5,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(groups)), [g[0] for g in groups])
        if k == 0:
            ax.invert_yaxis()                    # shared y: invert once
        ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel(xl)
        ax.set_xlim(left=0)
        _clean(ax)
    if len(groups) == 1:
        fig.text(.01, -.08, "Controlled pilot rows are added after the pilot runs.", fontsize=8, color=INK2)
    fig.suptitle("Latency and cost per turn (development sessions and controlled pilot measured separately)",
                 x=.01, ha="left", fontsize=12, fontweight="bold", y=1.0 + .35 / len(groups))
    fig.text(.01, -.16 if len(groups) == 1 else -.05,
             "Black tick = median. Development sessions are Jack's UI sessions (not an evaluation set, success not scored). "
             "Pilot: fixed cases, catalog-backed retrieval, Haiku 5.5; baseline makes no model calls.",
             fontsize=8, color=INK2)
    fig.subplots_adjust(wspace=.55)
    return _save(fig, out, "2_latency_cost")


def _pilot_label(pilot, arm):
    ms = [m for (a, _), v in pilot.items() if a == arm for m in v["manifests"]]
    heads = sorted({m.get("git_head") for m in ms})
    return f"{ms[0].get('eval_revision')}, {'/'.join(heads)}" if ms else ""


# ------------------------------------------------------------------ chart 3
def chart_recovery(agent_runs, out, session="20261206_144856_59b7", turn="turn_3"):
    ev = [json.loads(l) for l in (Path(agent_runs) / session / turn / "trace.jsonl").open()]
    t0 = datetime.fromisoformat(ev[0]["ts"])
    T = lambda e: (datetime.fromisoformat(e["ts"]) - t0).total_seconds()
    lanes = ["request parse", "model decision", "tool", "presentation gate"]
    lane_col = {"request parse": AQUA, "model decision": BLUE, "tool": VIOLET}
    fig, ax = plt.subplots(figsize=(13, 4.6))
    prev = 0.0
    attempts = []
    for e in ev[1:]:
        t, st = T(e), e["stage"]
        lane = {"parse": "request parse", "decision": "model decision"}.get(st)
        if st == "pool":
            lane = "tool"
        if st == "tool":
            name = e["summary"].split("(")[0]
            if name == "present":
                o = e.get("output") or {}
                attempts.append((t, bool(o.get("rejected")), o))
            else:
                ax.text(t, 2 - .38, name, fontsize=7.5, color=INK2, ha="center")
            lane = "tool"
        if lane and t - prev > .05:
            y = lanes.index(lane)
            ax.barh(y, t - prev, left=prev, color=lane_col[lane], height=.5, edgecolor="white", lw=1.5)
        prev = t if st in ("parse", "pool", "decision", "tool") else prev
    notes = ["claims 'non-dairy milk' / dairy-free not confirmed by checker\n-> rejected: CORRECT (unsupported diet claim)",
             "\"Neither is confirmed gluten-free or dairy-free yet\"\n-> rejected: accurate hedge (guard false positive)",
             "\"The cards list the gluten and dairy checks\"\n-> rejected: accurate (guard false positive)",
             "no diet words in message\n-> accepted; both cards shown"]
    for k, (t, rej, o) in enumerate(attempts):
        ax.scatter([t], [3], s=110, marker="X" if rej else "o", color=CRIT if rej else GOOD, zorder=3,
                   edgecolor="white", lw=1)
        ax.annotate(f"{k + 1}. " + (notes[k] if k < len(notes) else ""), (t, 3), xytext=(t - .25, 3.75 + k * .62),
                    fontsize=7.8, ha="right", va="center", color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=.6, shrinkA=0, shrinkB=6))
    t_end = T(ev[-1])
    first_rej = attempts[0][0]
    ax.axvspan(first_rej, t_end, color=WARN, alpha=.12, lw=0)
    ax.text((first_rej + t_end) / 2, -.75, f"after first rejection: {t_end - first_rej:.1f} s of {t_end:.1f} s turn",
            ha="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(lanes)), lanes); ax.set_ylim(6.2, -1.0)
    ax.set_xlim(0, t_end + .8); ax.set_xlabel("seconds since the turn started")
    _clean(ax)
    ax.legend(handles=[Line2D([], [], marker="X", ls="", color=CRIT, ms=9, label="presentation rejected by gate"),
                       Line2D([], [], marker="o", ls="", color=GOOD, ms=8, label="presentation accepted")],
              loc="upper left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"Failure and recovery: \"Different options\" (gluten-free + dairy-free matcha breakfast), "
                 f"session {session} {turn.replace('_', ' ')}", x=.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(.01, -.06, "What the harness changed: the presentation gate refused an unconfirmed dairy-free claim, so the "
             "person never saw it (correct). The same word-list guard then refused two accurate hedges, costing two extra "
             "model rounds before a claim-free message passed.\nDevelopment session (recorded trace, unscored); one turn, "
             "not a rate. Across 97 dev turns, 31 had >=1 rejection and all 31 ended with an accepted presentation "
             "(which does not show the rejections were right).", fontsize=8, color=INK2)
    return _save(fig, out, "3_failure_recovery")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-runs", required=True)
    ap.add_argument("--pilot", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "charts"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pilot = load_pilot(a.pilot)
    made = {"1": chart_outcomes(pilot, out), "2": chart_latency_cost(pilot, out), "3": chart_recovery(a.agent_runs, out)}
    print(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
