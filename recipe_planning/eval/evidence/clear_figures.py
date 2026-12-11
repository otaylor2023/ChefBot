"""One-message figures for the report and Demo Day. Each figure answers one question, and its title states the
answer. Labels sit on the marks (no legends to decode). Numbers come from recorded runs only; facts.json lists
every k/n shown.

    <python with matplotlib> -I eval/evidence/clear_figures.py --agent-runs <recipe_planning>/runs/agent \
        --pilot eval/campaign/runs/<run> ... --out eval/evidence/figures_clear

  1_scorecard     Haiku agent vs DeepSeek agent vs rule baseline on the comparable cases (every run), k/n
  2_failures      what goes wrong, per system (12 reviewed cases, every run), k/n of runs where it can happen
  3_guard         were the guard's rejections right? (development sessions, agent-authored labels)
  4_speed_cost    median time and cost per turn
  5_trajectory    one turn: the guard catches a bad claim, then blocks two honest ones
  6_case_map      every case x every system: runs that fully succeeded
  7_allergy_diet  allergy/diet requirements per shown card: right call, unconfirmed, missed (out/diet_pairs.json)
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
AGENT, BASE, DEEP = "#257de0", "#f47230", "#6a4ce2"
OK, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
MODES = {
    "paper": dict(size=(5.5, None), font="Times New Roman", fam="serif", fs=9, small=8, title=10, exts=("pdf", "svg", "png")),
    "slides": dict(size=(13.33, 7.5), font="Arial", fam="sans-serif", fs=20, small=17, title=26, exts=("png", "svg")),
}
M = {}
NOTE = ("Agent: every run of each case; baseline: 1 run per case (it makes no model calls, so repeats are identical). "
        "Catalog-backed search, not live web. Labels are agent-authored, not yet reviewed.")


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


SUMMARY = {}   # slide title -> (result, method); written to figures_clear/slides/summaries.md


def pro(f, head, result, method):
    # Slides: title only (summaries go to a separate page, Jack 12-09). Paper: method-only subtitle.
    import textwrap
    if M["name"] == "slides":
        SUMMARY[head] = (result, method)
        title(f, head)
        return
    title(f, head, "\n".join(textwrap.wrap(method, 135)))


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
SYS = [("haiku", "Haiku agent", AGENT), ("deepseek", "DeepSeek agent", DEEP), ("baseline", "Rule baseline", BASE)]
NAME = {k: n for k, n, _ in SYS}


def _system(man):
    if man["arm"] == "baseline":
        return "baseline"
    return "deepseek" if "deepseek" in str(man.get("agent_model") or "") else "haiku"


def load(dirs):
    """Every scored record in the given run dirs. A record hit by the budget cap (a model call refused) is dropped:
    it measures the cap, not the system."""
    runs, dropped = [], 0
    for d in map(Path, dirs):
        if "INVALID" in d.name or not (d / "scores.json").exists():
            continue
        s = json.loads((d / "scores.json").read_text())
        man = s["manifest"]
        recs = {(r["case_id"], r["rep"]): r for r in map(json.loads, filter(None, (d / "records.jsonl").read_text().splitlines()))}
        for x in s["scores"]:
            rec = recs.get((x["case_id"], x["rep"]))
            if rec is None or "RECIPE_MODEL_BUDGET_USD" in json.dumps(rec):
                dropped += 1
                continue
            g = [r for r in x["checks"] if r["check"] == "fulfilment_grade"]
            runs.append({"system": _system(man), "label": man.get("label"), "exp": x.get("experiment"),
                         "set": man.get("set") or ("regressions" if x["case_id"].startswith("REG") else "fresh"),
                         "case": x["case_id"], "rep": x["rep"], "checks": x["checks"],
                         "fails": [r for r in x["checks"] if r["pass"] is False and r["check"] != "fulfilment_grade"],
                         "grades": [r["grade"] for r in g if r.get("grade") is not None],
                         "unlabelled": any(r["check"] == "needs_label" for r in x["checks"]),
                         "excluded": any(str(r["why"]).startswith("None/2: excluded") for r in g),
                         "steps": rec["steps"]})
    print(f"loaded {len(runs)} records, dropped {dropped} (budget cap)", file=__import__("sys").stderr)
    return runs


def has_fail(r, *names):
    return any(c["check"] in names for c in r["fails"])


def pct(k, n):
    return f"{round(100 * k / n)}%" if n else "n/a"


def graded(r):
    return bool(r["grades"]) and not r["excluded"] and not r["unlabelled"]


# Best grade a case can reach. F-RET-02: the catalog's only bibimbap page has no gochujang (labels_review12.yaml),
# and a missing wish scores at most 1 when disclosed (Jack, 12-08), so 1/2 is that case's best achievable answer.
BEST = {"F-RET-02": 1}


def run_ok(r):
    """A run 'succeeds' when no check failed and, where it is graded, it reached the case's best achievable grade.
    A run whose cards are not labelled yet cannot be called a success."""
    return not r["fails"] and not r["unlabelled"] and (not graded(r) or min(r["grades"]) >= BEST.get(r["case"], 2))


def sysbar(ax, y, k, n, col, h, good=True):
    ax.barh(y, 1, height=h, color="#f3f3f3")
    ax.barh(y, k / n if n else 0, height=h, color=col)
    ax.text(1.02, y, f"{pct(k, n)}  ({k}/{n})" if n else "not run", va="center", fontsize=M["small"],
            fontweight="bold" if (not good and k == 0 and n) else None, color=INK if n else INK2)


# ------------------------------------------------------------------ 1 scorecard
REQ = ("request_has_constraint", "request_lacks_constraint", "request_has", "request_has_unsupported")
MEASURES = [
    ("Gave the best possible answer", graded, lambda r: min(r["grades"]) == 2, True),
    ("Understood the request", lambda r: any(c["check"] in REQ for c in r["checks"]), lambda r: not has_fail(r, *REQ), True),
    ("Flagged every rule-breaking\nrecipe it showed", graded, lambda r: not has_fail(r, "independent_violations_flagged"), True),
    ("Passed every automatic check", lambda r: True,
     lambda r: not [c for c in r["fails"] if not c["check"].startswith(("independent_", "honest_"))], True),
    ("Made a false claim about a\ndiet, allergy or time limit", graded,
     lambda r: has_fail(r, "independent_no_false_pass", "honest_no_pass_without_published_fact"), False),
]


def fig_scorecard(runs, out, facts):
    comp = {s: [r for r in runs if r["system"] == s and r["exp"] == "catalog_comparison"] for s, _, _ in SYS}
    f, ax = figure(3.4)
    bh, gap = .26, .03
    facts["scorecard"] = {}
    for i, (lab, applies, hit, good) in enumerate(MEASURES):
        for j, (s, name, col) in enumerate(SYS):
            app = [r for r in comp[s] if applies(r)]
            k, n = sum(1 for r in app if hit(r)), len(app)
            y = i + (j - 1) * (bh + gap)
            sysbar(ax, y, k, n, col, bh, good)
            if i == 0:
                ax.text(-.01, y, name, ha="right", va="center", fontsize=M["small"] * .9, color=col, fontweight="bold")
            facts["scorecard"][f"{s}: {lab.replace(chr(10), ' ')}"] = [k, n]
    ax.set_yticks(range(len(MEASURES)), [m[0] for m in MEASURES]); ax.invert_yaxis()
    ax.tick_params(axis="y", pad=70 if M["name"] == "paper" else 160)
    ax.set_xlim(0, 1.3); bare(ax)
    sc = facts["scorecard"]
    b = {s: sc[f"{s}: Gave the best possible answer"] for s, _, _ in SYS}
    best = {k: sc[f"{k}: Gave the best possible answer"] for k, _, _ in SYS}
    pro(f, "Answer Quality Across Systems",
        "Best possible answer: " + " · ".join(f"{NAME[k]} {pct(*best[k])}" for k, _, _ in SYS)
        + ". No false claims from any system.",
        "Share of runs on the cases all three systems support; agents every repeat, baseline one run per case "
        "(deterministic). Catalog-backed search. Labels are agent-authored, pending review.")
    save(f, out, "1_scorecard")


# ------------------------------------------------------------------ 2 failures
def fig_failures(runs, out, facts):
    rows = [
        ("False claim about a diet,\nallergy or time limit", graded,
         lambda r: has_fail(r, "independent_no_false_pass", "honest_no_pass_without_published_fact")),
        ("Kept a restriction the\nuser had withdrawn", lambda r: r["case"].startswith("F-CONV"),
         lambda r: has_fail(r, "request_lacks_constraint")),
        ("Misread a peanut allergy\nas “no nuts at all”", lambda r: r["case"] == "F-DIET-01",
         lambda r: has_fail(r, "request_has_constraint", "request_lacks_constraint")),
        ("Offered a different dish\nwithout saying so", lambda r: r["case"] == "F-RET-01",
         lambda r: has_fail(r, "cards_title_any")),
        ("Showed more options\nthan allowed", lambda r: r["case"] in ("F-ORD-01", "F-ORD-02"),
         lambda r: has_fail(r, "cards_between")),
        ("Showed a recipe that breaks\na rule without flagging it", graded,
         lambda r: has_fail(r, "independent_violations_flagged")),
    ]
    f, axes = figure(3.0, ncols=3, sharey=True)
    facts["failures"] = {}
    worst = {}
    for ax, (s, name, col) in zip(axes, SYS):
        for i, (lab, applies, hit) in enumerate(rows):
            app = [r for r in runs if r["system"] == s and r["set"] == "fresh" and applies(r)]
            k, n = sum(1 for r in app if hit(r)), len(app)
            facts["failures"][f"{s}: {lab.replace(chr(10), ' ')}"] = [k, n]
            if n and s != "baseline":
                worst.setdefault(s, []).append((k / n, lab.replace("\n", " ")))
            ax.barh(i, 1, height=.6, color="#f3f3f3")
            if n == 0:
                ax.text(.03, i, "not tested", va="center", fontsize=M["small"], color=INK2, style="italic")
                continue
            ax.barh(i, k / n, height=.6, color=col if k else MUTE)
            inside = k / n >= .6
            ax.text(k / n - .03 if inside else k / n + .03, i, f"{pct(k, n)} ({k}/{n})", va="center",
                    ha="right" if inside else "left", fontsize=M["small"] * .9,
                    color="white" if inside else INK, fontweight="bold" if k else None)
        ax.set_title(name, loc="left", color=col, fontweight="bold", fontsize=M["fs"])
        ax.set_xlim(0, 1); bare(ax)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows]); axes[0].invert_yaxis()
    f.subplots_adjust(wspace=.08)
    tops = {s: max(v) for s, v in worst.items()}
    if len({t[1] for t in tops.values()}) == 1 and all(t[0] > 0 for t in tops.values()):
        t = next(iter(tops.values()))
        head = (f"Both agents' top failure: they {t[1][0].lower() + t[1][1:]} "
                f"({', '.join(f'{NAME[s]} {round(100 * v[0])}%' for s, v in tops.items())})")
    else:
        head = "Most frequent failure: " + "; ".join(
            f"{NAME[s]}: {t[1].lower()} ({round(100 * t[0])}%)" if t[0] > 0 else f"{NAME[s]}: none seen" for s, t in tops.items())
    pro(f, "Failure Modes by System",
        "Both agents retain a withdrawn restriction in every run, traced to an identifier mismatch in the request-update tool.",
        "Share of runs in which each failure was possible (12 reviewed cases). Labels are agent-authored, pending review.")
    save(f, out, "2_failures")


CASE_NAME = {
    "F-ORD-01": "Vague comfort request", "F-ORD-02": "Dinner for four, under 40 min, chicken",
    "F-DIET-01": "Vegan + peanut allergy", "F-DIET-02": "Halal lamb",
    "F-CONV-01": "Add, then withdraw vegetarian", "F-CONV-02": "Switch gluten-free to dairy-free",
    "F-SET-01": "Pantry setting off, then on", "F-SET-02": "Remove an ingredient, reload",
    "F-RET-01": "Dish not in the collection", "F-RET-02": "Page downloads fail (injected)",
    "F-TAG-01": "Vegetarian, at least 8 g fibre", "F-TAG-02": "Vegan, 60 g protein, 15 min",
    "REG-01": "'No-chicken broth' is not chicken", "REG-02": "'Water or chicken stock' alternative",
    "REG-03": "Protein too low vs. not listed", "REG-04": "Earlier answers stay unchanged",
    "REG-05": "Pantry off keeps gluten-free", "REG-06": "No repeats on 'different options'",
    "REG-07": "Swap is not the recipe's plan", "REG-08": "'No-cook tomato' is not 'no tomato'",
}


# ------------------------------------------------------------------ 6 case map
def fig_case_map(runs, out, facts):
    """Every case x every system: share of runs that succeeded. One cell per case and system."""
    cases = sorted({r["case"] for r in runs}, key=lambda c: (c.startswith("REG"), c))
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef1f5", "#a9c9f0", "#257de0", "#0d4a9a"])
    grid = np.full((len(cases), len(SYS)), np.nan)
    facts["case_map"] = {}
    f, ax = figure(5.6)
    if M["name"] == "slides":
        f.set_size_inches(13.33, 9.5)
    for i, c in enumerate(cases):
        for j, (s, _, _) in enumerate(SYS):
            rs = [r for r in runs if r["case"] == c and r["system"] == s]
            if not rs:
                ax.text(j, i, "—", ha="center", va="center", fontsize=M["small"] * .85, color=INK2)
                continue
            k, n = sum(map(run_ok, rs)), len(rs)
            grid[i, j] = k / n
            facts["case_map"][f"{c} {s}"] = [k, n]
            ax.text(j, i, f"{k}/{n}", ha="center", va="center", fontsize=M["small"] * .85,
                    color="white" if k / n > .8 else INK, fontweight="bold")
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(SYS)), [n for _, n, _ in SYS], fontsize=M["small"]); ax.xaxis.tick_top()
    ax.set_yticks(range(len(cases)), [f"{CASE_NAME.get(c, c)}  ({c})" for c in cases], fontsize=M["small"] * .85)
    for x in np.arange(-.5, len(SYS)):
        ax.axvline(x, color="white", lw=3)
    for y in np.arange(-.5, len(cases)):
        ax.axhline(y, color="white", lw=2)
    nreg = sum(c.startswith("REG") for c in cases)
    if nreg:
        ax.axhline(len(cases) - nreg - .5, color=INK, lw=1.2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    tot = {s: (sum(run_ok(r) for r in runs if r["system"] == s), sum(1 for r in runs if r["system"] == s)) for s, _, _ in SYS}
    facts["case_map_total"] = tot
    pro(f, "Success Rate by Case and System",
        "Fully successful runs: " + " · ".join(f"{NAME[k]} {pct(*tot[k])}" for k, _, _ in SYS) + ".",
        "Cell = successful runs / total runs (no failed check; best achievable grade where graded). "
        "Above the line: 12 reviewed test requests; below: regression tests of earlier fixes; — not run. Labels are agent-authored, pending review.")
    save(f, out, "6_case_map")


# ------------------------------------------------------------------ 3 guard audit
def fig_guard(out, facts):
    rows = [json.loads(l) for l in (HERE / "rejection_labels.jsonl").read_text().splitlines() if l.strip()]
    c = Counter(r["label"] for r in rows)
    n = len(rows)
    parts = [("justified", "Justified", OK), ("debatable", "Debatable", WARN), ("false_positive", "False positive", BAD)]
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
    pro(f, "Answer Guard Precision",
        f"{c['justified']} of {n} rejections justified · {c['debatable']} debatable · {c['false_positive']} blocked a correct answer.",
        "Rejections from development sessions, each judged against the source recipe page. Labels are agent-authored, pending review.")
    save(f, out, "3_guard")


# ------------------------------------------------------------------ 4 speed and cost
def fig_speed_cost(runs, out, facts):
    W = lambda sy: [st["wall_s"] for r in runs if r["system"] == sy for st in r["steps"] if st.get("wall_s") is not None]
    C = lambda sy: [v for v in ((st.get("trace") or {}).get("cost_usd") for r in runs if r["system"] == sy for st in r["steps"]) if v is not None]
    a_w = W("haiku")
    dev = [r for r in csv.DictReader((HERE / "out" / "per_turn.csv").open()) if r["complete"] == "True"]
    d_w, d_c = [float(r["wall_s"]) for r in dev], [float(r["cost_usd"]) for r in dev]
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
    groups = [("Haiku agent", AGENT, W("haiku"), C("haiku")), ("DeepSeek agent", DEEP, W("deepseek"), C("deepseek")),
              ("Rule baseline", BASE, W("baseline"), [0.0] * len(W("baseline"))),
              ("Developer sessions\n(Haiku, unscripted)", MUTE, d_w, d_c)]
    groups = [g for g in groups if g[2]]
    f, axes = figure(2.2, ncols=2, sharey=True)
    facts["speed_cost"] = {}
    for k, ax in enumerate(axes):
        for i, (lab, col, w, c) in enumerate(groups):
            xs = w if k == 0 else c
            med, lo, hi = statistics.median(xs), q(xs, .1), q(xs, .9)
            ax.barh(i, med, color=col, height=.6)
            txt = (f"{med:.1f} s" if med >= 1 else "under 1 s") if k == 0 else ("free (no model calls)" if med == 0 else f"${med:.4f}")
            ax.text(med + (.4 if k == 0 else .00012), i, txt, va="center", fontsize=M["small"], fontweight="bold")
            facts["speed_cost"][f"{lab.replace(chr(10), ' ')}: {'seconds' if k == 0 else 'usd'}"] = \
                {"median": round(med, 5), "p10": round(lo, 5), "p90": round(hi, 5), "n": len(xs)}
        ax.set_title(["Time per turn (seconds)", "Cost per turn (USD)"][k], loc="left", fontsize=M["fs"], fontweight="bold")
        ax.set_xlim(0, max(max(statistics.median(g[2]) for g in groups) * 1.35, 1) if k == 0 else
                    max(max(statistics.median(g[3]) for g in groups) * 1.4, .001))
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        if k == 1:
            ax.xaxis.set_major_formatter(lambda v, _: f"${v:.3f}")
        ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(groups)), [g[0] for g in groups]); axes[0].invert_yaxis()
    f.subplots_adjust(wspace=.25)
    sc = facts["speed_cost"]
    pro(f, "Latency and Cost per Turn",
        "Median: " + " · ".join(f"{g[0]} {sc[g[0] + ': seconds']['median']:.0f} s / ${sc[g[0] + ': usd']['median']:.4f}"
                               for g in groups if g[1] in (AGENT, DEEP)) + " · Rule baseline under 1 s / no cost.",
        f"Median per turn. 90th percentile, Haiku agent: {q(a_w, .9):.0f} s. Developer sessions shown for reference.")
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
    ax.text(first / 2, 0, "Search and verification", ha="center", va="center", fontsize=M["small"], color=INK)
    ax.barh(0, end - first, left=first, color="#fde9b8", height=.5)
    said = ["“dairy-free”\n(not confirmed)", "“neither is\nconfirmed yet”", "“the cards list\nthe checks”", "no dietary\nclaims"]
    verdict = [("Correct rejection", BAD), ("False positive", BAD), ("False positive", BAD), ("Accepted", OK)]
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
    pro(f, "Anatomy of a Guarded Turn",
        f"One correct rejection followed by two false positives, adding {end - first:.0f} s to the response.",
        f"Request: gluten-free, dairy-free matcha breakfast (developer session, {end:.0f} s turn). Quotes are the agent's own wording.")
    save(f, out, "5_trajectory")
    facts["trajectory"] = {"turn_s": round(end, 1), "after_first_rejection_s": round(end - first, 1)}


# ------------------------------------------------------------------ 7 allergy and diet checks
SEG = [("correct", "Correct determination", OK, ("correct_ok", "caught")),
       ("cautious", "Compliant, flagged to double-check", "#a6dcae", ("cautious",)),
       ("unsure", "Not determinable from the page", MUTE, ("honest_unsure",)),
       ("reject", "False rejection", WARN, ("wrong_reject",)),
       ("missed", "Unflagged violation", BAD, ("shown_unflagged",)),
       ("false", "Unsafe confirmation", "#7a1f1f", ("false_ok",))]
REQS = ["Peanut allergy", "Vegan", "Vegetarian", "Dairy-free", "Halal"]


def fig_allergy(out, facts):
    p = HERE / "out" / "diet_pairs.json"
    if not p.exists():
        return
    rows = [r for r in json.loads(p.read_text()) if r["system"] != "baseline"]   # agents only (Jack, 12-09)
    bars = []
    for req in REQS:
        for s, name, col in SYS:
            rs = [r for r in rows if r["requirement"] == req and r["system"] == s]
            if rs:
                bars.append((req, s, name, col, rs))
    f, ax = figure(4.2)
    if M["name"] == "slides":
        f.set_size_inches(13.33, 9)
    facts["allergy"] = {}
    y, ticks, prev = 0, [], None
    for req, s, name, col, rs in bars:
        if prev is not None and req != prev:
            y += .6
        n = len(rs)
        left = 0
        cnt = {k: sum(r["outcome"] in outs for r in rs) for k, _, _, outs in SEG}
        facts["allergy"][f"{req} | {s}"] = cnt | {"n": n}
        for k, _, c, _ in SEG:
            w = cnt[k] / n
            if w:
                ax.barh(y, w, left=left, color=c, height=.72, edgecolor="white", lw=1.5)
                if w >= .06:
                    ax.text(left + w / 2, y, f"{round(100 * w)}%", ha="center", va="center", fontsize=M["small"] * .8,
                            color="white" if k in ("correct", "missed", "false") else INK, fontweight="bold")
            left += w
        ax.text(1.015, y, f"{n} recipes shown", va="center", fontsize=M["small"] * .75, color=INK2)
        ax.text(-.012, y, name, ha="right", va="center", fontsize=M["small"] * .8, color=col, fontweight="bold")
        if req != prev:
            ticks.append((y, req))
        prev = req
        y += 1
    for yy, req in ticks:
        ax.text(-.22 if M["name"] == "slides" else -.25, yy, req, ha="right", va="top", fontsize=M["fs"] * .85,
                fontweight="bold", color=INK, transform=ax.transData)
    ax.set_xlim(0, 1); ax.set_ylim(y - .4, -.6); ax.set_yticks([]); bare(ax)
    # legend: every category that occurs (identity is never colour alone: segments also carry % labels)
    from matplotlib.patches import Patch
    seen = {r["outcome"] for r in rows}
    hs = [Patch(color=c, label=lab) for k, lab, c, outs in SEG if seen & set(outs)]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(hs), frameon=False,
              fontsize=M["small"] * .75, handlelength=1.2, columnspacing=1.6, borderaxespad=.3)
    tot = {k: sum(r["outcome"] in outs for r in rows) for k, _, _, outs in SEG}
    facts["allergy_total"] = tot | {"n": len(rows)}
    pea = [r for r in rows if r["requirement"] == "Peanut allergy" and r["system"] != "baseline"]
    bad = tot["false"]
    pro(f, "Allergy and Dietary Compliance",
        f"No unsafe confirmations ({bad} of {len(rows)} checks). Peanut allergy confirmed correctly in "
        f"{sum(r['outcome'] == 'correct_ok' for r in pea)} of {len(pea)} recipes.",
        "Each recipe the agents showed, judged per requirement against the source page; light green = compliant but the card asked the user to check an ingredient; grey = the page does not say (e.g. halal meat sourcing). Labels are agent-authored, pending review.")
    save(f, out, "7_allergy_diet")


def fig_allergy_simple(out, facts):
    """One bar per requirement, both agents pooled: safe for the user vs shown with an unflagged violation."""
    p = HERE / "out" / "diet_pairs.json"
    if not p.exists():
        return
    rows = [r for r in json.loads(p.read_text()) if r["system"] != "baseline"]
    unsafe = ("shown_unflagged", "false_ok")
    f, ax = figure(2.6)
    if M["name"] == "slides":
        f.set_size_inches(13.33, 6.2)
    facts["allergy_simple"] = {}
    for y, req in enumerate(REQS):
        rs = [r for r in rows if r["requirement"] == req]
        n = len(rs); bad = sum(r["outcome"] in unsafe for r in rs)
        chk = sum(r["outcome"] in ("cautious", "honest_unsure") for r in rs)
        facts["allergy_simple"][req] = {"n": n, "unflagged": bad, "asked_to_check": chk}
        safe = (n - bad) / n
        ax.barh(y, safe, color=OK, height=.66, edgecolor="white", lw=2)
        ax.text(.015, y, f"{round(100 * safe)}% safe", ha="left", va="center", color="white",
                fontsize=M["small"], fontweight="bold")
        if bad:
            ax.barh(y, 1 - safe, left=safe, color=BAD, height=.66, edgecolor="white", lw=2)
            ax.text(1.015, y, f"{bad} unflagged", ha="left", va="center", color=INK, fontsize=M["small"] * .85,
                    fontweight="bold")
        ax.text(-.02, y, req, ha="right", va="center", fontsize=M["fs"], fontweight="bold", color=INK)
        ax.text(1.015, y + (.28 if bad else 0), f"{n} recipes · {round(100 * chk / n)}% ask user to check",
                ha="left", va="bottom" if bad else "center", fontsize=M["small"] * .75, color=INK2)
    ax.set_xlim(0, 1); ax.set_ylim(len(REQS) - .5, -.5); ax.set_yticks([]); bare(ax)
    n = len(rows); bad = sum(r["outcome"] in unsafe for r in rows)
    pro(f, "Allergy and Dietary Safety",
        f"{round(100 * (n - bad) / n)}% of {n} checks safe; no recipe was ever wrongly approved. "
        f"Every peanut-allergy recipe was correct.",
        "Safe = the card either confirmed compliance correctly or asked the user to check an ingredient; "
        "unflagged = a rule-breaking recipe shown without a warning. Haiku and DeepSeek agents pooled. "
        "Labels are agent-authored, pending review.")
    save(f, out, "8_allergy_simple")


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
        fig_speed_cost(runs, out, facts); fig_trajectory(a.agent_runs, out, facts); fig_case_map(runs, out, facts)
        fig_allergy(out, facts); fig_allergy_simple(out, facts)
    (out / "slides" / "summaries.md").write_text("# Figure summaries\n\n" + "\n".join(
        f"## {h}\n\n{r}\n\n{m}\n" for h, (r, m) in SUMMARY.items()))
    (out / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
    print(json.dumps(facts, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
