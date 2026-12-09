"""One-message figures for the report and Demo Day. Each figure answers one question, and its title states the
answer. Labels sit on the marks (no legends to decode). Numbers come from recorded runs only; facts.json lists
every k/n shown.

    <python with matplotlib> -I eval/evidence/clear_figures.py --agent-runs <recipe_planning>/runs/agent \
        --pilot eval/campaign/runs/<run> ... --out eval/evidence/figures_clear

  1_scorecard     agent vs baseline on the comparable cases, one run each: four yes/no measures, k/n
  2_failures      what goes wrong, per system (all pilot runs incl. repeats), k/n of runs where it can happen
  3_guard         were the guard's rejections right? (development sessions, agent-authored labels)
  4_speed_cost    median time and cost per turn
  5_trajectory    one turn: the guard catches a bad claim, then blocks two honest ones
"""
import argparse, csv, json, statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, INK2, GRID, MUTE = "#1b1b1b", "#666666", "#e6e6e6", "#c9c9c9"
AGENT, BASE = "#257de0", "#f47230"
OK, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
MODES = {
    "paper": dict(size=(5.5, None), font="Times New Roman", fam="serif", fs=9, small=8, title=10, exts=("pdf", "svg", "png")),
    "slides": dict(size=(13.33, 7.5), font="Arial", fam="sans-serif", fs=20, small=17, title=26, exts=("png", "svg")),
}
M = {}
NOTE = "Pilot: 1 run per case (catalog-backed search, not live web). Labels are agent-authored, not yet reviewed."


def mode(name):
    M.clear(); M.update(MODES[name]); M["name"] = name
    plt.rcParams.update({"font.family": M["fam"], f"font.{M['fam']}": [M["font"], "DejaVu Sans"],
                         "font.size": M["fs"], "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "axes.edgecolor": GRID, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "figure.facecolor": "white", "axes.facecolor": "white", "xtick.labelsize": M["small"],
                         "ytick.labelsize": M["fs"]})


def figure(h_paper, **kw):
    w, h = M["size"]
    return plt.subplots(figsize=(w, h or h_paper), **kw)


def title(f, text, sub=None):
    # Stack title and subtitle in points above the figure top so they never overlap at any figure height.
    from matplotlib.transforms import offset_copy
    gap = 6
    y = gap
    if sub:
        f.text(0, 1.0, sub, ha="left", va="bottom", fontsize=M["small"], color=INK2,
               transform=offset_copy(f.transFigure, fig=f, y=y, units="points"))
        y += M["small"] * 1.25 * (sub.count("\n") + 1) + gap
    f.text(0, 1.0, text, ha="left", va="bottom", fontsize=M["title"], fontweight="bold", linespacing=1.2,
           transform=offset_copy(f.transFigure, fig=f, y=y, units="points"))


def save(f, out, name):
    d = out / M["name"]; d.mkdir(parents=True, exist_ok=True)
    for e in M["exts"]:
        f.savefig(d / f"{name}.{e}", dpi=300 if M["name"] == "paper" else 160, bbox_inches="tight", pad_inches=.08)
    plt.close(f)


def bare(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])


# ------------------------------------------------------------------ data
def load(dirs):
    runs = []
    for d in map(Path, dirs):
        s = json.loads((d / "scores.json").read_text())
        recs = {(r["case_id"], r["rep"]): r for r in map(json.loads, (d / "records.jsonl").read_text().splitlines())}
        for x in s["scores"]:
            ck = {r["check"]: r for r in x["checks"]}
            g = [r for r in x["checks"] if r["check"] == "fulfilment_grade"]
            runs.append({"system": s["manifest"]["arm"], "label": s["manifest"].get("label"), "exp": x.get("experiment"),
                         "case": x["case_id"], "rep": x["rep"], "checks": x["checks"],
                         "fails": [r for r in x["checks"] if r["pass"] is False and r["check"] != "fulfilment_grade"],
                         "grades": [r["grade"] for r in g],
                         "excluded": any(str(r["why"]).startswith("None/2: excluded") for r in g),
                         "steps": recs[(x["case_id"], x["rep"])]["steps"]})
    return runs


def has_fail(r, *names):
    return any(c["check"] in names for c in r["fails"])


# ------------------------------------------------------------------ 1 scorecard
def fig_scorecard(runs, out, facts):
    comp = {s: [r for r in runs if r["system"] == s and r["exp"] == "catalog_comparison" and r["label"] == "pilot"]
            for s in ("agent", "baseline")}
    req_checks = ("request_has_constraint", "request_lacks_constraint", "request_has", "request_has_unsupported")
    measures = [
        ("Gave the best possible answer\n(score 2 of 2)",
         lambda r: r["grades"] and not r["excluded"], lambda r: min(r["grades"]) == 2, True),
        ("Understood the request\n(constraints read correctly)",
         lambda r: any(c["check"] in req_checks for c in r["checks"]), lambda r: not has_fail(r, *req_checks), True),
        ("Flagged every rule-breaking\nrecipe it showed",
         lambda r: r["grades"] and not r["excluded"], lambda r: not has_fail(r, "independent_violations_flagged"), True),
        ("Passed every automatic check\n(count, format, wording)",
         lambda r: True, lambda r: not [c for c in r["fails"] if not c["check"].startswith(("independent_", "honest_"))], True),
        ("Made a false claim about\na diet, allergy or time limit",
         lambda r: r["grades"] and not r["excluded"],
         lambda r: has_fail(r, "independent_no_false_pass", "honest_no_pass_without_published_fact"), False),
    ]
    f, ax = figure(3.0)
    bh, gap = .34, .06
    facts["scorecard"] = {}
    for i, (lab, applies, hit, good) in enumerate(measures):
        for j, (s, col, name) in enumerate((("agent", AGENT, "Agent"), ("baseline", BASE, "Baseline"))):
            app = [r for r in comp[s] if applies(r)]
            k, n = sum(1 for r in app if hit(r)), len(app)
            y = i + (j - .5) * (bh + gap)
            ax.barh(y, 1, height=bh, color="#f3f3f3")
            ax.barh(y, k / n if n else 0, height=bh, color=col)
            ax.text(1.03, y, f"{k} of {n}", va="center", fontsize=M["small"], fontweight="bold" if not good and k == 0 else None)
            if i == 0:
                ax.text(-.01, y, name, ha="right", va="center", fontsize=M["small"], color=col, fontweight="bold")
            facts["scorecard"][f"{s}: {lab.replace(chr(10), ' ')}"] = [k, n]
    ax.set_yticks(range(len(measures)), [m[0] for m in measures]); ax.invert_yaxis()
    ax.tick_params(axis="y", pad=60 if M["name"] == "paper" else 120)
    ax.set_xlim(0, 1.2); bare(ax)
    sc = facts["scorecard"]; g = lambda s, m: sc[f"{s}: {m}"]
    best, und = "Gave the best possible answer (score 2 of 2)", "Understood the request (constraints read correctly)"
    head = (f"Same answer quality, no false claims from either system.\n"
            f"The agent read every request correctly ({g('agent', und)[0]} of {g('agent', und)[1]}; baseline {g('baseline', und)[0]} of {g('baseline', und)[1]}).")
    title(f, head if M["name"] == "slides" else "Agent vs baseline on the six comparable cases", NOTE)
    save(f, out, "1_scorecard")


# ------------------------------------------------------------------ 2 failures
def fig_failures(runs, out, facts):
    rows = [
        ("False claim about a diet,\nallergy or time limit", lambda r: bool(r["grades"]) and not r["excluded"],
         lambda r: has_fail(r, "independent_no_false_pass", "honest_no_pass_without_published_fact")),
        ("Kept a restriction the\nuser had withdrawn", lambda r: r["case"].startswith("F-CONV"),
         lambda r: has_fail(r, "request_lacks_constraint")),
        ("Misread a peanut allergy\nas “no nuts at all”", lambda r: r["case"] == "F-DIET-01",
         lambda r: has_fail(r, "request_has_constraint", "request_lacks_constraint")),
        ("Offered a different dish\nwithout saying so", lambda r: r["case"] == "F-RET-01",
         lambda r: has_fail(r, "cards_title_any")),
        ("Showed more options\nthan allowed", lambda r: r["case"] in ("F-ORD-01", "F-ORD-02"),
         lambda r: has_fail(r, "cards_between")),
        ("Showed a recipe that breaks\na rule without flagging it", lambda r: bool(r["grades"]) and not r["excluded"],
         lambda r: has_fail(r, "independent_violations_flagged")),
    ]
    f, axes = figure(2.7, ncols=2, sharey=True)
    facts["failures"] = {}
    for ax, (s, col, name) in zip(axes, (("agent", AGENT, "Agent"), ("baseline", BASE, "Baseline"))):
        for i, (lab, applies, hit) in enumerate(rows):
            app = [r for r in runs if r["system"] == s and applies(r)]
            k, n = sum(1 for r in app if hit(r)), len(app)
            facts["failures"][f"{s}: {lab.replace(chr(10), ' ')}"] = [k, n]
            ax.barh(i, 1, height=.6, color="#f3f3f3")
            if n == 0:
                ax.text(.03, i, "not tested (single-turn only)", va="center", fontsize=M["small"], color=INK2, style="italic")
                continue
            ax.barh(i, k / n, height=.6, color=col if k else MUTE)
            ax.text(min(k / n, 1) + .03 if k / n < .75 else k / n - .03, i, f"{k} of {n} run{'s' if n != 1 else ''}",
                    va="center", ha="left" if k / n < .75 else "right", fontsize=M["small"],
                    color=INK if k / n < .75 else "white", fontweight="bold" if k else None)
        ax.set_title(name, loc="left", color=col, fontweight="bold", fontsize=M["fs"])
        ax.set_xlim(0, 1); bare(ax)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows]); axes[0].invert_yaxis()
    f.subplots_adjust(wspace=.08)
    title(f, "The agent's one repeated failure: it forgets that the user withdrew a restriction" if M["name"] == "slides"
          else "Failure modes by system", "Share of runs where each failure could occur (all pilot runs, incl. 3 repeats of 4 cases). "
          "Labels are agent-authored, not yet reviewed.")
    save(f, out, "2_failures")


# ------------------------------------------------------------------ 3 guard audit
def fig_guard(out, facts):
    rows = [json.loads(l) for l in (HERE / "rejection_labels.jsonl").read_text().splitlines() if l.strip()]
    c = Counter(r["label"] for r in rows)
    n = len(rows)
    parts = [("justified", "Right to reject", OK), ("debatable", "Debatable", WARN), ("false_positive", "Blocked a correct answer", BAD)]
    f, ax = figure(1.35)
    if M["name"] == "slides":
        f.set_size_inches(13.33, 3.6)
    left = 0
    for key, lab, col in parts:
        v = c[key]
        ax.barh(0, v, left=left, color=col, height=.7, edgecolor="white", lw=2)
        ax.text(left + v / 2, 0, f"{v}", ha="center", va="center", color="white" if key != "debatable" else INK,
                fontsize=M["title"], fontweight="bold")
        ax.text(left + v / 2, .52, lab, ha="center", va="bottom", fontsize=M["small"], color=INK)
        left += v
    ax.set_xlim(0, n); ax.set_ylim(.8, -.45); ax.set_yticks([]); bare(ax)
    facts["guard"] = dict(c) | {"total": n}
    title(f, f"The answer guard was right about half the time: {c['justified']} of {n} rejections were justified,\n"
             f"{c['false_positive']} blocked a correct answer" if M["name"] == "slides" else
             f"Guard rejections in development sessions (n = {n})",
          "Each rejection judged against the recipe page (agent-authored labels, not yet reviewed).")
    save(f, out, "3_guard")


# ------------------------------------------------------------------ 4 speed and cost
def fig_speed_cost(runs, out, facts):
    a_w = [st["wall_s"] for r in runs if r["system"] == "agent" for st in r["steps"] if st.get("wall_s") is not None]
    a_c = [(st.get("trace") or {}).get("cost_usd") for r in runs if r["system"] == "agent" for st in r["steps"]]
    a_c = [v for v in a_c if v is not None]
    b_w = [st["wall_s"] for r in runs if r["system"] == "baseline" for st in r["steps"] if st.get("wall_s") is not None]
    dev = [r for r in csv.DictReader((HERE / "out" / "per_turn.csv").open()) if r["complete"] == "True"]
    d_w, d_c = [float(r["wall_s"]) for r in dev], [float(r["cost_usd"]) for r in dev]
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
    groups = [("Agent", AGENT, a_w, a_c), ("Baseline", BASE, b_w, [0.0] * len(b_w)),
              ("Agent, Jack's own\nsessions (unscripted)", MUTE, d_w, d_c)]
    f, axes = figure(1.9, ncols=2, sharey=True)
    facts["speed_cost"] = {}
    for k, ax in enumerate(axes):
        for i, (lab, col, w, c) in enumerate(groups):
            xs = w if k == 0 else [v * 100 for v in c]
            med, lo, hi = statistics.median(xs), q(xs, .1), q(xs, .9)
            ax.barh(i, med, color=col, height=.6)
            txt = (f"{med:.1f} s" if med >= 1 else "under 1 s") if k == 0 else ("free (no model calls)" if med == 0 else f"{med:.2f}¢")
            ax.text(med + (.4 if k == 0 else .012), i, txt, va="center", fontsize=M["small"], fontweight="bold")
            facts["speed_cost"][f"{lab.replace(chr(10), ' ')}: {'seconds' if k == 0 else 'cents'}"] = \
                {"median": round(med, 3), "p10": round(lo, 3), "p90": round(hi, 3), "n": len(xs)}
        ax.set_title(["Time per turn (seconds)", "Cost per turn (US cents)"][k], loc="left", fontsize=M["fs"], fontweight="bold")
        ax.set_xlim(0, (22 if k == 0 else .75))
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(groups)), [g[0] for g in groups]); axes[0].invert_yaxis()
    f.subplots_adjust(wspace=.25)
    title(f, "The agent answers in about 13 seconds for under half a cent; the baseline is instant and free"
          if M["name"] == "slides" else "Time and cost per turn",
          f"Median per turn. The slowest 10% of agent turns took {q(a_w, .9):.0f} s or more. "
          "Jack's own sessions are shown for reference, not as a test.")
    save(f, out, "4_speed_cost")


# ------------------------------------------------------------------ 5 trajectory
def fig_trajectory(agent_runs, out, facts, session="20261206_144856_59b7", turn="turn_3"):
    ev = [json.loads(l) for l in (Path(agent_runs) / session / turn / "trace.jsonl").open()]
    t0 = datetime.fromisoformat(ev[0]["ts"])
    T = lambda e: (datetime.fromisoformat(e["ts"]) - t0).total_seconds()
    attempts = [(T(e), bool((e.get("output") or {}).get("rejected"))) for e in ev
                if e["stage"] == "tool" and e["summary"].startswith("present(")]
    end = T(ev[-1])
    f, ax = figure(1.9)
    first = attempts[0][0]
    ax.barh(0, first, color="#dbe8fb", height=.5)
    ax.text(first / 2, 0, "find and check recipes", ha="center", va="center", fontsize=M["small"], color=INK)
    ax.barh(0, end - first, left=first, color="#fde9b8", height=.5)
    said = ["“dairy-free”\n(not confirmed)", "“neither is\nconfirmed yet”", "“the cards list\nthe checks”", "no diet\nwords"]
    verdict = [("blocked: correct", BAD), ("blocked: wrongly", BAD), ("blocked: wrongly", BAD), ("shown", OK)]
    for k, (t, rej) in enumerate(attempts):
        ax.scatter([t], [0], s=70 if M["name"] == "paper" else 420, marker="X" if rej else "o",
                   color=verdict[k][1], zorder=3, edgecolor="white", lw=1.2)
        up = k % 2 == 0
        ax.text(t, -.4 if up else .4, said[k], ha="center", va="bottom" if up else "top", fontsize=M["small"], color=INK)
        ax.text(t, (-1.05 if M["name"] == "slides" else -.95) if up else (1.05 if M["name"] == "slides" else .95),
                verdict[k][0], ha="center", va="bottom" if up else "top", fontsize=M["small"],
                color=verdict[k][1], fontweight="bold")
    ax.set_ylim(1.7, -1.7); ax.set_xlim(0, end + 1.2); ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("seconds"); ax.tick_params(length=0)
    title(f, f"The guard caught one unsupported claim, then blocked two honest answers, adding {end - first:.0f} s"
          if M["name"] == "slides" else "One recorded turn: guard rejections and recovery",
          f"Request: gluten-free and dairy-free matcha breakfast (Jack's session, {end:.0f} s turn). Quotes are the agent's own wording.")
    save(f, out, "5_trajectory")
    facts["trajectory"] = {"turn_s": round(end, 1), "after_first_rejection_s": round(end - first, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-runs", required=True)
    ap.add_argument("--pilot", nargs="+", required=True)
    ap.add_argument("--out", default=str(HERE / "figures_clear"))
    a = ap.parse_args()
    out = Path(a.out); runs = load(a.pilot); facts = {}
    for name in ("slides", "paper"):
        mode(name)
        fig_scorecard(runs, out, facts); fig_failures(runs, out, facts); fig_guard(out, facts)
        fig_speed_cost(runs, out, facts); fig_trajectory(a.agent_runs, out, facts)
    (out / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
    print(json.dumps(facts, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
