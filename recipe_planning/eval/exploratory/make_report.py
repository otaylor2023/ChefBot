"""Build eval/exploratory/REPORT.md from the saved result files (no network). Run from recipe_planning/:
    ~/.venvs/recipe_agent/bin/python eval/exploratory/make_report.py
"""
import collections
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def load(tag, name):
    f = R / tag / name
    if not f.exists():
        return None
    if f.suffix == ".jsonl":
        return [json.loads(l) for l in f.read_text().splitlines()]
    return json.loads(f.read_text())


def interp_table(tag, title):
    d = load(tag, "interpret.json")
    if not d:
        return f"_{title}: not run_\n"
    rows = d["rows"]
    keys = [("missed_hard", "missed hard constraint"), ("invented_hard", "invented HARD constraint"), ("invented", "invented constraint (any)"),
            ("hard_as_soft", "hard read as soft"), ("soft_as_hard", "soft read as hard"), ("missed_soft", "missed soft preference"),
            ("scope", "guest-scope mistake"), ("hard_unsupported_missed", "uncheckable hard requirement not captured"),
            ("unsupported_proxy", "uncheckable requirement replaced by a proxy"),
            ("soft_unsupported_missed", "uncheckable soft wish dropped"), ("recent_missed", "recent meal missed"),
            ("variety", "variety wish wrong"), ("clarify", "clarification wrong"), ("servings", "servings wrong")]
    out = [f"**{title}** ({len(rows)} cases, cases sha {d['cases_sha']}): exact {sum(r['exact'] for r in rows)}, "
           f"cases with a critical error {sum(r['critical'] for r in rows)}\n",
           "| error | cases | ids |", "|---|---|---|"]
    for k, lab in keys:
        ids = [r["id"] for r in rows if r.get(k)]
        if ids:
            out.append(f"| {lab} | {len(ids)} | {', '.join(ids[:16])}{' …' if len(ids) > 16 else ''} |")
    return "\n".join(out) + "\n"


def live_section(tag, title):
    a = load(tag, "analysis.json")
    if not a:
        return f"_{title}: not run_\n"
    n = len(a)
    st = collections.Counter(s for x in a for s in x["stages"])
    lines = [f"**{title}**: {n} cases reached live search + extraction (rule parser; no model calls; $0.00 model cost).",
             f"- search calls {sum(x['searches'] for x in a)}, page fetches {sum(x['fetches'] for x in a)}, "
             f"mean wall time {sum(x['wall_s'] for x in a) / n:.1f} s (max {max(x['wall_s'] for x in a):.0f} s)",
             f"- roundup pages expanded {sum(x['roundups'] for x in a)}, video/social pages skipped {sum(x['skipped_video'] for x in a)}, "
             f"fetch failures (403/429/timeouts) {sum(x['fetch_failures'] for x in a)}",
             f"- readable recipe pages per case: mean {sum(x['readable'] for x in a) / n:.1f}; cases with any **eligible** recipe: "
             f"{sum(x['eligible'] > 0 for x in a)}; cases with a close option (eligible or missing ≤2 items): {sum(x['close'] > 0 for x in a)}; "
             f"automatic usefulness proxy: {sum(x['useful_auto'] for x in a)}/{n}",
             f"- blockers: unit conversions unknown {sum(x['unit_unknown_blockers'] for x in a)}, ingredients outside the reviewed food list "
             f"{sum(x['diet_unknown_blockers'] for x in a)}",
             f"- recheck against the robot kitchen/profile, reusing candidates (0 searches): "
             f"{sum(1 for x in a if x.get('recheck_robot'))} cases, mean {sum((x.get('recheck_robot') or {}).get('s', 0) for x in a) / n:.2f} s",
             "", "First failing stage (a case can have several):", "", "| stage | cases |", "|---|---|"]
    for k, v in st.most_common():
        lines.append(f"| {k} | {v} |")
    cats = collections.defaultdict(list)
    for x in a:
        cats[x["cat"]].append(x)
    lines += ["", "| category | live cases | any eligible | close option | proxy useful |", "|---|---|---|---|---|"]
    for c, v in cats.items():
        lines.append(f"| {c} | {len(v)} | {sum(x['eligible'] > 0 for x in v)} | {sum(x['close'] > 0 for x in v)} | {sum(x['useful_auto'] for x in v)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(interp_table("run1", "run1"))
    print(live_section("run1", "run1 live"))
