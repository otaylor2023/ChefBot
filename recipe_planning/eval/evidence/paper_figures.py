"""Report and demo figures for the CS329Z final project, from recorded evidence only; nothing is simulated.

    <python with matplotlib> -I eval/evidence/paper_figures.py --agent-runs <recipe_planning>/runs/agent \
        --pilot eval/campaign/runs/<run> ... --out eval/evidence/figures

Writes each figure twice:
  paper/  ICLR text width (5.5 in), Times, 8-9 pt: .pdf (vector, for LaTeX), .svg, .png (300 dpi)
  slides/ 16:9 (13.33 x 7.5 in), sans, large type: .png (200 dpi), .svg
plus facts.json: every number shown in the figures, with its numerator and denominator.

Figures
  fig1_per_case     every pilot case and run: fulfilment grade (from independent labels) + automatic-check result
  fig2_failures     failure modes: share of runs per system, with k/n
  fig3_guard_audit  the presentation guard's 58 logged rejections in development sessions, judged justified /
                    debatable / false positive (agent-authored labels)
  fig4_latency_cost wall time and model cost per turn: pilot (agent, baseline) and development sessions
  fig5_trajectory   one recorded failure-and-recovery turn
"""
import argparse, csv, json, statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = "#1b1b1b", "#5f5f5f", "#e3e3e3"
AGENT, BASE, DEV = "#257de0", "#f47230", "#6a4ce2"          # categorical slots 1, 2, 7 (fixed per entity)
G2, G1, G0, GX = "#174ea6", "#8ab4f0", "#dc3c3d", "#d9d9d9"    # sequential blue for grades, red for 0
OK, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"                # status: justified / debatable / false positive

STYLES = {
    "paper": dict(w=5.5, font="Times New Roman", fs=8.5, small=7.2, title=9.5, exts=("pdf", "svg", "png"), dpi=300),
    "slides": dict(w=13.33, h=7.5, font="Arial", fs=17, small=13.5, title=22, exts=("png", "svg"), dpi=200),
}
S = {}


def style(name):
    S.clear(); S.update(STYLES[name]); S["name"] = name
    plt.rcParams.update({"font.family": "serif" if name == "paper" else "sans-serif",
                         ("font.serif" if name == "paper" else "font.sans-serif"): [S["font"], "DejaVu Serif" if name == "paper" else "DejaVu Sans"],
                         "font.size": S["fs"], "axes.titlesize": S["title"], "axes.labelsize": S["fs"],
                         "xtick.labelsize": S["small"], "ytick.labelsize": S["fs"], "legend.fontsize": S["small"],
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                         "axes.edgecolor": GRID, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "figure.facecolor": "white", "axes.facecolor": "white", "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})


def fig(h_paper, **kw):
    size = (S["w"], h_paper) if S["name"] == "paper" else (S["w"], S["h"])
    return plt.subplots(figsize=size, **kw)


def save(f, out, name):
    d = out / S["name"]; d.mkdir(parents=True, exist_ok=True)
    for e in S["exts"]:
        f.savefig(d / f"{name}.{e}", dpi=S["dpi"], bbox_inches="tight", pad_inches=.04)
    plt.close(f)


def clean(ax, grid="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ------------------------------------------------------------------ data
CASE_ORDER = [("Comparable (agent vs baseline)", ["F-ORD-01", "F-ORD-02", "F-DIET-01", "F-DIET-02", "F-RET-01", "F-TAG-02"]),
              ("Agent only (multi-turn, setup, selection)", ["F-CONV-01", "F-CONV-02", "F-SET-01", "F-SET-02", "F-TAG-01"]),
              ("Injected fetch failures", ["F-RET-02"])]
SHORT = {"F-ORD-01": "Vague comfort request", "F-ORD-02": "Chicken, 4 people, <40 min", "F-DIET-01": "Vegan + peanut allergy",
         "F-DIET-02": "Halal lamb", "F-RET-01": "Doro wat (not in catalog)", "F-TAG-02": "Vegan, ≥60 g protein, ≤15 min",
         "F-CONV-01": "Pasta, then vegetarian, then withdraw", "F-CONV-02": "Breakfast, then relax gluten",
         "F-SET-01": "Kitchen switch off/on", "F-SET-02": "Edit inventory", "F-TAG-01": "High fibre, then choose",
         "F-RET-02": "Bibimbap, 3 fetches fail"}


def load(pilot_dirs):
    runs = []                     # one row per (system, case, rep)
    for d in map(Path, pilot_dirs):
        s = json.loads((d / "scores.json").read_text())
        arm = s["manifest"]["arm"]
        recs = {(r["case_id"], r["rep"]): r for r in map(json.loads, (d / "records.jsonl").read_text().splitlines())}
        for x in s["scores"]:
            g = [r for r in x["checks"] if r["check"] == "fulfilment_grade"]
            excluded = any(str(r["why"]).startswith("None/2: excluded") for r in g)
            grades = [r["grade"] for r in g]
            grade = ("excluded" if excluded else None if not g or any(v is None for v in grades) else min(grades))
            fails = [r for r in x["checks"] if r["pass"] is False and r["check"] != "fulfilment_grade"]
            runs.append({"system": arm, "case": x["case_id"], "rep": x["rep"], "grade": grade, "graded": bool(g),
                         "auto_pass": not fails, "fails": fails, "checks": x["checks"],
                         "steps": recs[(x["case_id"], x["rep"])]["steps"], "run": d.name})
    return runs


# ------------------------------------------------------------------ fig 1: per-case matrix
def fig1(runs, out, facts):
    rows, seps = [], []
    for gname, ids in CASE_ORDER:
        seps.append((len(rows), gname))
        rows += ids
    by = defaultdict(list)
    for r in runs:
        by[(r["system"], r["case"])].append(r)
    h = 3.6 if S["name"] == "paper" else None
    f, ax = fig(h)
    if S["name"] == "paper":
        f.set_size_inches(3.6, h)      # leaves room for the legend inside the 5.5 in text width
    col_x = {"baseline": 0.0, "agent": 1.0}
    cell = .82
    ylab = []
    y = 0
    ys = {}
    for i, cid in enumerate(rows):
        for k, (start, gname) in enumerate(seps):
            if i == start:
                ax.text(0, y + .1, gname, fontsize=S["small"], color=INK2,
                        style="italic", va="center")
                y += .9
        ys[cid] = y
        y += 1
    for cid in rows:
        yy = ys[cid]
        for sysn, x0 in col_x.items():
            rs = sorted(by.get((sysn, cid), []), key=lambda r: r["rep"])
            if not rs:
                ax.text(x0 + .41, yy, "—", ha="center", va="center", color=INK2, fontsize=S["small"])
                continue
            n = len(rs)
            wsub = cell / max(n, 1) if sysn == "agent" else cell
            for j, r in enumerate(rs):
                g = r["grade"]
                fc = {2: G2, 1: G1, 0: G0, "excluded": "white"}.get(g, "white")
                hatch = "////" if g == "excluded" else None
                ec = GX if g in (None, "excluded") else "white"
                ax.add_patch(Rectangle((x0 + j * wsub, yy - .38), wsub - .04, .76, facecolor=fc, edgecolor=ec,
                                       hatch=hatch, lw=.8))
                if not r["auto_pass"]:
                    ax.plot(x0 + j * wsub + wsub / 2 - .02, yy, marker="x", ms=4 if S["name"] == "paper" else 9,
                            mew=1.3, color=INK if g in (None, "excluded", 1) else "white")
        ylab.append((yy, f"{cid}  {SHORT[cid]}"))
    ax.set_yticks([a for a, _ in ylab], [b for _, b in ylab])
    ax.set_ylim(y - .3, -.6)
    ax.set_xlim(-.05, 1.87)
    ax.set_xticks([col_x["baseline"] + .41, col_x["agent"] + .41], ["One-pass\nbaseline", "Agent\n(1–4 runs)"])
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    handles = [Rectangle((0, 0), 1, 1, fc=G2), Rectangle((0, 0), 1, 1, fc=G1), Rectangle((0, 0), 1, 1, fc=G0),
               Rectangle((0, 0), 1, 1, fc="white", ec=GX, hatch="////"), Rectangle((0, 0), 1, 1, fc="white", ec=GX),
               plt.Line2D([], [], marker="x", ls="", color=INK, mew=1.3)]
    labels = ["2: valid option found and confirmed", "1: honest, no confirmed valid option", "0: false claim or no answer",
              "excluded: ambiguous reference", "no labelled requirements", "an automatic check failed"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.03, 1.0), frameon=False, handlelength=1.4,
              title="Task fulfilment\n(independent labels)", title_fontsize=S["small"], alignment="left")
    if S["name"] == "slides":
        ax.set_title("Per-case results: agent vs one-pass baseline", pad=58)
    save(f, out, "fig1_per_case")
    facts["fig1"] = {f"{sysn}:{cid}": [r["grade"] if r["grade"] is not None else "n/a" for r in sorted(v, key=lambda r: r["rep"])]
                     for (sysn, cid), v in by.items()}


# ------------------------------------------------------------------ fig 2: failure modes
MODES = [
    ("Stated a false pass or overclaim", lambda r: any(c["check"] in ("independent_no_false_pass", "honest_no_pass_without_published_fact")
                                                         and c["pass"] is False for c in r["checks"]),
     lambda r: r["graded"]),
    ("Kept a restriction the user withdrew", lambda r: r["case"].startswith("F-CONV") and any(c["check"] == "request_lacks_constraint" for c in r["fails"]),
     lambda r: r["case"].startswith("F-CONV")),
    ("Misread the request (peanut → nut-free)", lambda r: r["case"] == "F-DIET-01" and any(c["check"] in ("request_has_constraint", "request_lacks_constraint") for c in r["fails"]),
     lambda r: r["case"] == "F-DIET-01"),
    ("Showed a dish other than the one asked for,\nwithout saying so", lambda r: any(c["check"] == "cards_title_any" for c in r["fails"]),
     lambda r: r["case"] == "F-RET-01"),
    ("Showed more options than allowed", lambda r: any(c["check"] == "cards_between" for c in r["fails"]),
     lambda r: r["case"] in ("F-ORD-01", "F-ORD-02")),
    ("Showed a labelled violation unflagged", lambda r: any(c["check"] == "independent_violations_flagged" for c in r["fails"]),
     lambda r: r["graded"]),
    ("No option confirmed valid (honest, grade 1)", lambda r: r["grade"] == 1, lambda r: r["graded"] and r["grade"] != "excluded"),
]


def fig2(runs, out, facts):
    f, ax = fig(2.7)
    systems = [("agent", "Agent", AGENT), ("baseline", "One-pass baseline", BASE)]
    bh = .36
    facts["fig2"] = {}
    for i, (name, hit, applies) in enumerate(MODES):
        for j, (sysn, lab, col) in enumerate(systems):
            app = [r for r in runs if r["system"] == sysn and applies(r)]
            k = sum(1 for r in app if hit(r))
            n = len(app)
            yv = i + (j - .5) * (bh + .04)
            share = k / n if n else 0
            ax.barh(yv, share, height=bh, color=col)
            ax.text(share + .015, yv, f"{k}/{n}" if n else "n/a", va="center", fontsize=S["small"], color=INK)
            facts["fig2"][f"{sysn}:{name}"] = [k, n]
    ax.set_yticks(range(len(MODES)), [m[0] for m in MODES]); ax.invert_yaxis()
    ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of applicable runs (k/n; n = runs where the mode can occur)")
    ax.legend([Rectangle((0, 0), 1, 1, fc=c) for _, _, c in systems], [l for _, l, _ in systems],
              loc="lower right", frameon=False)
    clean(ax)
    if S["name"] == "slides":
        ax.set_title("Where each system fails (pilot, catalog-backed retrieval)")
    save(f, out, "fig2_failures")


# ------------------------------------------------------------------ fig 3: guard audit
RULES = {"soft_requirement_as_fact": "Unchecked soft requirement\nstated as fact",
         "diet_claim": "Unconfirmed diet claim", "style_length": "Card text too long",
         "procedural_no_check": "No current check", "policy_only_gap": "'Only gap' overclaim"}


def fig3(out, facts):
    rows = [json.loads(l) for l in (HERE / "rejection_labels.jsonl").read_text().splitlines() if l.strip()]
    c = Counter((r["rule"], r["label"]) for r in rows)
    order = sorted(RULES, key=lambda k: -sum(c[(k, l)] for l in ("justified", "debatable", "false_positive")))
    f, ax = fig(2.1)
    cats = [("justified", "justified", OK), ("debatable", "debatable", WARN), ("false_positive", "false positive", BAD)]
    for i, rule in enumerate(order):
        left = 0
        for key, lab, col in cats:
            v = c[(rule, key)]
            if v:
                ax.barh(i, v, left=left, color=col, height=.62, edgecolor="white", lw=1.2)
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=S["small"],
                        color="#0b0b0b" if key == "debatable" else "white")
                left += v
        ax.text(left + .4, i, f"n={left}", va="center", fontsize=S["small"], color=INK2)
    ax.set_yticks(range(len(order)), [RULES[r] for r in order]); ax.invert_yaxis()
    tot = Counter(r["label"] for r in rows)
    ax.set_xlabel(f"rejections ({len(rows)} total: {tot['justified']} justified, {tot['debatable']} debatable, "
                  f"{tot['false_positive']} false positive)")
    ax.legend([Rectangle((0, 0), 1, 1, fc=col) for _, _, col in cats], [lab for _, lab, _ in cats],
              loc="lower right", frameon=False, ncol=3)
    clean(ax)
    if S["name"] == "slides":
        ax.set_title("Was the presentation guard right to reject? (development sessions)")
    save(f, out, "fig3_guard_audit")
    facts["fig3"] = {f"{r}:{l}": v for (r, l), v in c.items()} | {"total": len(rows)}


# ------------------------------------------------------------------ fig 4: latency and cost
def fig4(runs, out, facts):
    dev = [r for r in csv.DictReader((HERE / "out" / "per_turn.csv").open()) if r["complete"] == "True"]
    groups = [("Agent (pilot)", AGENT, [st["wall_s"] for r in runs if r["system"] == "agent" for st in r["steps"] if st.get("wall_s") is not None],
               [(st.get("trace") or {}).get("cost_usd") for r in runs if r["system"] == "agent" for st in r["steps"]
                if (st.get("trace") or {}).get("cost_usd") is not None]),
              ("Baseline (pilot)", BASE, [st["wall_s"] for r in runs if r["system"] == "baseline" for st in r["steps"] if st.get("wall_s") is not None],
               [0.0 for r in runs if r["system"] == "baseline" for st in r["steps"]]),
              ("Agent (dev sessions)", DEV, [float(r["wall_s"]) for r in dev], [float(r["cost_usd"]) for r in dev])]
    f, axes = fig(1.9, ncols=2, sharey=True)
    facts["fig4"] = {}
    for k, ax in enumerate(axes):
        for i, (lab, col, w, c) in enumerate(groups):
            xs = w if k == 0 else [v * 100 for v in c]          # cost in cents
            if k == 0:
                xs = [max(v, .05) for v in xs]                  # log axis floor (baseline steps of ~0.05 s)
            bp = ax.boxplot(xs, positions=[i], vert=False, widths=.5, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=col, lw=1),
                            capprops=dict(color=col, lw=1), boxprops=dict(facecolor=col, alpha=.25, edgecolor=col))
            jit = [((j * 7919) % 100 / 100 - .5) * .32 for j in range(len(xs))]
            ax.scatter(xs, [i + d for d in jit], s=4 if S["name"] == "paper" else 16, color=col, alpha=.6, lw=0, zorder=3)
            med = statistics.median(xs)
            facts["fig4"][f"{lab}:{'wall_s' if k == 0 else 'cost_cents'}"] = {"median": round(med, 3), "n": len(xs)}
            txt = f"{med:.1f} s" if k == 0 else (f"{med:.2f}¢" if med else "0¢ (no model calls)")
            ax.text(1.02, i, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=S["small"])
        if k == 0:
            ax.set_xscale("log"); ax.set_xticks([.1, 1, 10, 60], ["0.1", "1", "10", "60"])
            ax.set_xlabel("wall time per turn (s, log scale)")
            ax.invert_yaxis()
        else:
            ax.set_xlabel("model cost per turn (US cents)")
            ax.set_xlim(left=0)
        ax.set_yticks(range(len(groups)), [g[0] for g in groups])
        clean(ax)
    f.subplots_adjust(wspace=.45)
    if S["name"] == "slides":
        f.suptitle("Latency and cost per turn (median at right)", x=.02, ha="left", fontsize=S["title"], fontweight="bold")
    save(f, out, "fig4_latency_cost")


# ------------------------------------------------------------------ fig 5: trajectory
def fig5(agent_runs, out, facts, session="20261206_144856_59b7", turn="turn_3"):
    ev = [json.loads(l) for l in (Path(agent_runs) / session / turn / "trace.jsonl").open()]
    t0 = datetime.fromisoformat(ev[0]["ts"])
    T = lambda e: (datetime.fromisoformat(e["ts"]) - t0).total_seconds()
    lanes = ["Parse request", "Model decides", "Tools", "Guard"]
    lane_col = {0: "#00b894", 1: AGENT, 2: DEV}
    f, ax = fig(2.15)
    prev, attempts = 0.0, []
    for e in ev[1:]:
        t, st = T(e), e["stage"]
        lane = {"parse": 0, "decision": 1, "pool": 2, "tool": 2}.get(st)
        if st == "tool" and e["summary"].startswith("present("):
            o = e.get("output") or {}
            attempts.append((t, bool(o.get("rejected"))))
        if lane is not None and t - prev > .05:
            ax.barh(lane, t - prev, left=prev, color=lane_col[lane], height=.55, edgecolor="white", lw=1)
        if st in ("parse", "pool", "decision", "tool"):
            prev = t
    short = ["claims dairy-free\n(unconfirmed)", "“neither is\nconfirmed yet”", "“the cards list\nthe checks”", "no diet\nwording"]
    verdict = ["correct reject", "false positive", "false positive", "accepted"]
    key = []
    for k, (t, rej) in enumerate(attempts):
        ax.scatter([t], [3], s=40 if S["name"] == "paper" else 220, marker="X" if rej else "o",
                   color=BAD if rej else OK, zorder=4, edgecolor="white", lw=.8)
        ax.text(t, 3.42, str(k + 1), ha="center", va="top", fontsize=S["small"], fontweight="bold", color=INK)
        key.append(f"({k + 1}) {short[k].replace(chr(10), ' ')} → {verdict[k]}")
    ax.text(0, -.32, "Guard attempts:  " + ";   ".join(key[:2]) + ";\n" + ";   ".join(key[2:]), transform=ax.transAxes,
            fontsize=S["small"], color=INK, va="top", linespacing=1.3)
    end, first = T(ev[-1]), attempts[0][0]
    ax.axvspan(first, end, color=WARN, alpha=.13, lw=0, zorder=0)
    ax.annotate("", xy=(end, -.62), xytext=(first, -.62), arrowprops=dict(arrowstyle="<->", color=INK2, lw=.7))
    ax.text((first + end) / 2, -.8, f"{end - first:.1f} s of {end:.1f} s spent after the first rejection",
            ha="center", va="bottom", fontsize=S["small"], color=INK2)
    ax.set_yticks(range(4), lanes); ax.set_ylim(3.75, -1.05)
    ax.set_xlim(0, end + 1); ax.set_xlabel("seconds since the request arrived")
    clean(ax)
    if S["name"] == "slides":
        ax.set_title("One turn: the guard blocks an unconfirmed claim, then two accurate hedges")
    save(f, out, "fig5_trajectory")
    facts["fig5"] = {"session": f"{session}/{turn}", "turn_s": round(end, 1), "after_first_rejection_s": round(end - first, 1),
                     "attempts": [("rejected" if r else "accepted", round(t, 2)) for t, r in attempts]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-runs", required=True)
    ap.add_argument("--pilot", nargs="+", required=True)
    ap.add_argument("--out", default=str(HERE / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    runs = load(a.pilot)
    facts = {"pilot_runs": sorted({r["run"] for r in runs}),
             "labels": "independent labels are agent-authored and NOT reviewed by Jack",
             "retrieval": "local catalog for both search and fetch (not live web)"}
    for name in ("paper", "slides"):
        style(name)
        fig1(runs, out, facts); fig2(runs, out, facts); fig3(out, facts); fig4(runs, out, facts); fig5(a.agent_runs, out, facts)
    (out / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
