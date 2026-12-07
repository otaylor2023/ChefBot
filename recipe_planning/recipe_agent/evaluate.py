"""Evaluation over the labeled scenarios (eval/scenarios.yaml) and the frozen fixture web.

Two layers, reported separately with denominators:
  1. CHECK layer (retrieval removed): every fixture page is evaluated for every scenario and compared with the
     hand-labeled feasible set -> false eligible / false rejected (with the dimension that rejected it), label
     accuracy on the pages a scenario labels, parse accuracy.
  2. END-TO-END, per strategy (loop vs one_pass) and budget: retrieval coverage of the feasible set, request
     success, valid top-k, abstention (correct / unnecessary), first stage that diverged, efficiency.

python -m recipe_agent eval [--scenarios eval/scenarios.yaml] [--out eval/results] [--repeats N]
"""
from __future__ import annotations
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import yaml
from .agent import Budget, run_agent
from .capability import load_profile
from .checks import evaluate_with_variants
from .extract import build_candidate
from .request import parse_request, update_request
from .snapshot import load_snapshot
from .web import FixtureFetcher, FixtureSearch, FixtureWeb, normalize_url

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
BUDGETS = {"standard": Budget(max_rounds=3, max_fetches=12, max_results=3, results_per_query=8),
           "tight": Budget(max_rounds=3, max_fetches=6, max_results=3, results_per_query=4)}


def _req(sc):
    r = parse_request(sc["question"])
    for f in sc.get("followups") or []:
        r = update_request(r, f)
    return r


def parse_score(sc, req) -> tuple[int, int, list]:
    got = {(c.kind, c.value, c.force) for c in req.constraints}
    want = [tuple(map(str, c)) for c in sc.get("constraints", [])]
    missing = [w for w in want if w not in got]
    return len(want) - len(missing), len(want), missing


def check_layer(sc, web: FixtureWeb, cache: dict) -> dict:
    snap = load_snapshot(FIX / "kitchens" / f"{sc.get('snapshot') or 'home_v1'}.json")
    prof = load_profile(sc.get("profile") or snap.capability_profile)
    req = _req(sc)
    if sc.get("clarification"):
        return {"skipped": "clarification scenario"}
    want = set(sc.get("eligible", []))
    out = {"false_eligible": [], "false_rejected": [], "labels_ok": 0, "labels_n": 0, "label_misses": [],
           "pages": 0, "unknown_correct": 0, "unknown_n": 0}
    for p in web.pages.values():
        if p.get("status", 200) != 200:
            continue
        pid = p["id"]
        if pid not in cache:
            body, ct = FixtureWeb.render(p)
            cache[pid] = build_candidate(p["url"], body, content_type=ct)
        rec = evaluate_with_variants(cache[pid], req, snap, prof)
        out["pages"] += 1
        if rec.label == "eligible" and pid not in want:
            out["false_eligible"].append(pid)
        if rec.label != "eligible" and pid in want:
            out["false_rejected"].append({"page": pid, "label": rec.label,
                                          "dims": sorted({b.dimension for b in rec.blockers}),
                                          "first": rec.blockers[0].explanation if rec.blockers else ""})
        exp = (sc.get("labels") or {}).get(pid)
        if exp:
            out["labels_n"] += 1
            if exp == rec.label:
                out["labels_ok"] += 1
            else:
                out["label_misses"].append({"page": pid, "want": exp, "got": rec.label})
            if exp == "needs_clarification":
                out["unknown_n"] += 1
                out["unknown_correct"] += rec.label == "needs_clarification"
    return out


def e2e(sc, web, strategy, budget) -> dict:
    snap = load_snapshot(FIX / "kitchens" / f"{sc.get('snapshot') or 'home_v1'}.json")
    prof = load_profile(sc.get("profile") or snap.capability_profile)
    req = _req(sc)
    res, tr = run_agent(req, snap, prof, FixtureSearch(web), FixtureFetcher(web), strategy=strategy, budget=budget,
                        run_id=f"eval_{sc['id']}_{strategy}")
    id_of = {normalize_url(p["url"]): p["id"] for p in web.pages.values()}
    page = {cid: id_of.get(normalize_url(c["url"]), "?") for cid, c in res.candidates.items()}
    want = set(sc.get("eligible", []))
    fetched = set(page.values())
    eligible = {page[r["candidate_id"]] for r in res.recommendations if r["label"] == "eligible"}
    shown = [page[c] for c in res.shortlist]
    ok_parse, n_parse, _ = parse_score(sc, req)
    if sc.get("clarification"):
        stage = "ok" if res.status == "needs_clarification" else "parse"
    elif ok_parse < n_parse:
        stage = "parse"
    elif eligible - want or (sc.get("must_not_eligible") and set(sc["must_not_eligible"]) & eligible):
        stage = "check (false eligible)"
    elif want and not (fetched & want):
        stage = "retrieval"
    elif want and not (eligible & want):
        stage = "check (false rejected)"
    elif want and not shown:
        stage = "rank"
    else:
        stage = "ok"
    return {"status": res.status, "stop": res.stop_reason, "fetched_feasible": len(fetched & want), "feasible": len(want),
            "eligible_returned": len(eligible), "false_eligible": sorted(eligible - want),
            "shown": shown, "shown_valid": sum(s in want for s in shown),
            "success": bool(want) and bool(eligible & want),
            "abstain_correct": (not want) and not eligible, "abstain_unneeded": bool(want) and not eligible,
            "first_failure": stage, "searches": res.metrics["searches"], "fetches": res.metrics["fetches"],
            "rounds": len(res.rounds),
            "constraint_retention": _retention(res), "outcomes": res.outcomes}


def _retention(res) -> bool:
    """Every hard request constraint is applied to every evaluated candidate (appears in its results)."""
    hard = [c["id"] for c in res.request["constraints"] if c["force"] == "hard"]
    return all(any(r["constraint_id"] == h for r in rec["results"]) for rec in res.recommendations for h in hard)


def main(scenarios_path: Path, out_dir: Path, repeats: int = 1) -> Path:
    spec = yaml.safe_load(scenarios_path.read_text())
    defaults = spec.get("defaults") or {}
    scen = [{**{k: v for k, v in defaults.items() if v is not None}, **sc} for sc in spec["scenarios"]]
    web = FixtureWeb(FIX / "web")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = out_dir / stamp
    out.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    rows = []
    for sc in scen:
        req = _req(sc)
        ok, n, missing = parse_score(sc, req)
        row = {"id": sc["id"], "layer": sc["layer"], "question": sc["question"], "parse_ok": ok, "parse_n": n,
               "parse_missing": missing, "check": check_layer(sc, web, cache), "e2e": {}}
        for bname, b in BUDGETS.items():
            for strat in ("one_pass", "loop"):
                runs = [e2e(sc, web, strat, b) for _ in range(repeats)]
                row["e2e"][f"{strat}/{bname}"] = runs[0] | {"repeat_agree": all(r == runs[0] for r in runs)}
        rows.append(row)
    summary = summarize(rows)
    (out / "per_scenario.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "REPORT.md").write_text(report_md(summary, rows, scenarios_path))
    print((out / "REPORT.md").read_text())
    return out


def summarize(rows) -> dict:
    s: dict = {"scenarios": len(rows)}
    s["parse"] = {"constraints_ok": sum(r["parse_ok"] for r in rows), "constraints": sum(r["parse_n"] for r in rows),
                  "scenarios_fully_parsed": sum(r["parse_ok"] == r["parse_n"] for r in rows)}
    chk = [r["check"] for r in rows if "pages" in r["check"]]
    fr_dims = Counter(d for c in chk for f in c["false_rejected"] for d in f["dims"])
    s["check"] = {"scenario_page_pairs": sum(c["pages"] for c in chk),
                  "false_eligible": sum(len(c["false_eligible"]) for c in chk),
                  "false_rejected": sum(len(c["false_rejected"]) for c in chk),
                  "false_rejected_by_dimension": dict(fr_dims),
                  "labels_ok": sum(c["labels_ok"] for c in chk), "labels_n": sum(c["labels_n"] for c in chk),
                  "unknown_correct": sum(c["unknown_correct"] for c in chk), "unknown_n": sum(c["unknown_n"] for c in chk)}
    s["e2e"] = {}
    for key in rows[0]["e2e"]:
        es = [r["e2e"][key] for r in rows]
        with_feasible = [e for e in es if e["feasible"]]
        without = [e for e in es if not e["feasible"]]
        shown = sum(len(e["shown"]) for e in es)
        s["e2e"][key] = {
            "request_success": f"{sum(e['success'] for e in with_feasible)}/{len(with_feasible)}",
            "retrieval_coverage": f"{sum(e['fetched_feasible'] for e in with_feasible)}/{sum(e['feasible'] for e in with_feasible)}",
            "valid_top_k": f"{sum(e['shown_valid'] for e in es)}/{shown}",
            "false_eligible_returned": sum(len(e["false_eligible"]) for e in es),
            "abstain_correct": f"{sum(e['abstain_correct'] for e in without)}/{len(without)}",
            "abstain_unneeded": f"{sum(e['abstain_unneeded'] for e in with_feasible)}/{len(with_feasible)}",
            "constraint_retention": f"{sum(e['constraint_retention'] for e in es)}/{len(es)}",
            "first_failure": dict(Counter(e["first_failure"] for e in es)),
            "searches": sum(e["searches"] for e in es), "fetches": sum(e["fetches"] for e in es),
            "mean_eligible_shown": round(shown / len(es), 2),
            "outcomes": {k: sum(e.get("outcomes", {}).get(k, 0) for e in es) for k in
                         ("feasible", "confirmed_infeasible", "unresolved", "extraction_failure", "retrieval_failure")}}
    by_layer = defaultdict(list)
    for r in rows:
        by_layer[r["layer"]].append(r["e2e"]["loop/standard"]["first_failure"] == "ok")
    s["loop_standard_ok_by_layer"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_layer.items())}
    return s


def report_md(s, rows, path) -> str:
    L = [f"# Recipe agent evaluation ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Scenarios: {s['scenarios']} from `{path.name}` over the SYNTHETIC fixture web (hand-labeled; deterministic, "
         "no model calls: extraction = cue pre-screen). Repository-internal results, not a claim about live sites.", "",
         "## Request interpretation", "",
         f"- expected constraints recovered (kind, value, force): {s['parse']['constraints_ok']}/{s['parse']['constraints']}",
         f"- scenarios fully parsed: {s['parse']['scenarios_fully_parsed']}/{s['scenarios']}", "",
         "## Check layer (every page x every scenario, retrieval removed)", "",
         f"- scenario-page pairs: {s['check']['scenario_page_pairs']}",
         f"- false eligible: **{s['check']['false_eligible']}**   false rejected: **{s['check']['false_rejected']}**"
         f" (by blocking dimension: {s['check']['false_rejected_by_dimension']})",
         f"- labeled non-eligible pages with the expected label: {s['check']['labels_ok']}/{s['check']['labels_n']}"
         f" (of which needs-clarification: {s['check']['unknown_correct']}/{s['check']['unknown_n']})", "",
         "## End to end: one pass vs failure-informed loop, same budget", "",
         "| strategy/budget | request success | retrieval coverage | valid top-k | false eligible | abstain correct | "
         "unneeded abstain | retention | searches | fetches | first failure |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in s["e2e"].items():
        L.append(f"| {k} | {e['request_success']} | {e['retrieval_coverage']} | {e['valid_top_k']} | {e['false_eligible_returned']} | "
                 f"{e['abstain_correct']} | {e['abstain_unneeded']} | {e['constraint_retention']} | {e['searches']} | {e['fetches']} | "
                 f"{e['first_failure']} |")
    L += ["", "Budgets: standard = 3 rounds / 12 fetches / 8 results per query; tight = 3 rounds / 6 fetches / 4 results per query.",
          "Request success = at least one eligible result when the labeled feasible set is non-empty. Retrieval coverage = "
          "feasible pages fetched / feasible pages. Valid top-k = shown results that are in the feasible set.", "",
          f"loop/standard scenarios with no divergence, by layer: {s['loop_standard_ok_by_layer']}", "",
          "### Candidate outcomes (all candidates evaluated, summed over scenarios)", "",
          "| strategy/budget | feasible | confirmed infeasible | unresolved | extraction failure | retrieval failure |",
          "|---|---|---|---|---|---|"] + [
          f"| {k} | " + " | ".join(str(e["outcomes"][x]) for x in ("feasible", "confirmed_infeasible", "unresolved",
                                                                  "extraction_failure", "retrieval_failure")) + " |"
          for k, e in s["e2e"].items()] + ["",
          "## Divergences (first failing stage)", ""]
    for r in rows:
        c = r["check"]
        issues = []
        if r["parse_missing"]:
            issues.append(f"parse missing {r['parse_missing']}")
        if c.get("false_eligible"):
            issues.append(f"check false eligible {c['false_eligible']}")
        if c.get("false_rejected"):
            issues.append("check false rejected " + "; ".join(f"{f['page']} ({f['label']}: {f['first'][:70]})" for f in c["false_rejected"]))
        if c.get("label_misses"):
            issues.append(f"label misses {c['label_misses']}")
        for k, e in r["e2e"].items():
            if e["first_failure"] != "ok":
                issues.append(f"{k}: {e['first_failure']}")
        if issues:
            L.append(f"- **{r['id']}** ({r['layer']}) {r['question']!r}: " + " | ".join(issues))
    return "\n".join(L) + "\n"
