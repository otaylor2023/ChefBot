"""Evidence extraction from recorded orchestrating-agent sessions (read-only; no model, search or server calls).

Usage (from recipe_planning/):
    python3 -I eval/evidence/analyze.py --runs <recipe_planning>/runs/agent --out eval/evidence/out

What it reads: runs/agent/<session>/turn_<n>/{trace.jsonl,result.json}. These are DEVELOPMENT sessions (UI
exploration by Jack and Claude), not an evaluation set: they support effort, latency and recovery statistics,
not task-success rates.

Latency accounting: a turn's direct children (parse, decision, tool, pool, result) run sequentially and their
latency_ms sum to the turn's wall_s (checked per turn and reported as `child_sum_gap_s`). Top-level events
without a parent (fetch, check, ingest, recipe_ir, web_search, ...) happen INSIDE tool calls and are never added
to the breakdown, so nothing is double counted. Missing timings stay missing.
"""
import argparse, collections, csv, json, re, statistics
from pathlib import Path


def tool_name(e):
    return e["summary"].split("(", 1)[0].strip()


def load_turn(tdir: Path):
    tp = tdir / "trace.jsonl"
    ev = [json.loads(l) for l in tp.read_text().splitlines() if l.strip()] if tp.exists() else []
    rp = tdir / "result.json"
    res = json.loads(rp.read_text()) if rp.exists() else None
    return ev, res


def analyse_turn(sid, tdir, ev, res):
    root = next((e for e in ev if e["stage"] == "turn"), None)
    kids = [e for e in ev if root and e.get("parent_id") == root["event_id"]]
    row = {"session": sid, "period": period(sid), "turn": tdir.name, "complete": res is not None,
           "message": ((root or {}).get("input") or {}).get("message"),
           "action": (((root or {}).get("input") or {}).get("action") or {}).get("type") if root else None,
           "code_rev": ((root or {}).get("meta") or {}).get("code_rev"),
           "wall_s": (res or {}).get("wall_s"), "result_type": (res or {}).get("type")}
    models = sorted({(e.get("meta") or {}).get("fn", "").split("(")[-1].rstrip(")") for e in ev
                     if (e.get("meta") or {}).get("kind") == "llm"} - {""})
    row["models"] = ";".join(models)
    dec = [e for e in kids if e["stage"] == "decision"]
    tools = [e for e in kids if e["stage"] == "tool"]
    row["decisions"] = len(dec)
    row["parse_model_calls"] = sum(1 for e in kids if e["stage"] == "parse" and (e.get("meta") or {}).get("kind") == "llm")
    row["parse_cached"] = sum(1 for e in kids if e["stage"] == "parse" and (e.get("meta") or {}).get("kind") == "cache")
    row["ir_model_calls"] = sum(1 for e in ev if e["stage"] == "recipe_ir" and (e.get("meta") or {}).get("kind") == "llm")
    row["model_calls"] = row["decisions"] + row["parse_model_calls"] + row["ir_model_calls"]
    toks = [(e.get("output") or {}).get("tokens") for e in dec]
    toks = [t for t in toks if t]
    row["tokens_in"] = sum(t[0] for t in toks) if toks else None
    row["tokens_out"] = sum(t[1] for t in toks) if toks else None
    row["max_context_in"] = max(t[0] for t in toks) if toks else None
    # parse events carry no cost_usd; their cost sits in output.parser.calls (counted only when not a cache replay)
    parse_cost = sum(c.get("cost_usd") or 0 for e in kids if e["stage"] == "parse"
                     and (e.get("meta") or {}).get("kind") != "cache" and "cached" not in (e.get("summary") or "")
                     for c in (((e.get("output") or {}).get("parser") or {}).get("calls") or []) if isinstance(c, dict))
    row["parse_cost_usd"] = round(parse_cost, 6)
    row["cost_usd"] = round(sum(e.get("cost_usd") or 0 for e in ev) + parse_cost, 6)
    tc = collections.Counter(tool_name(e) for e in tools)
    row["tool_calls"] = len(tools)
    for k in ("search_corpus", "search_web", "check", "recipe_facts", "assess_requirement", "present",
              "update_request", "ask_user"):
        row[f"t_{k}"] = tc.get(k, 0)
    row["web_search_external"] = sum(1 for e in ev if e["stage"] == "web_search")
    row["fetches"] = sum(1 for e in ev if e["stage"] == "fetch")
    # repeated work: identical tool call (name + args) issued again in the same turn
    sig = collections.Counter(e["summary"].split(" -> ")[0] for e in tools)
    row["repeated_tool_calls"] = sum(n - 1 for n in sig.values() if n > 1)
    # failures and recovery (as recorded in tool outputs)
    pres = [e for e in tools if tool_name(e) == "present"]
    rej = [e for e in pres if ((e.get("output") or {}).get("rejected"))]
    row["present_rejected"] = len(rej)
    row["present_accepted_after_rejection"] = bool(rej) and any(
        not (e.get("output") or {}).get("rejected") or (e.get("output") or {}).get("accepted")
        for e in pres if e["ts"] > rej[0]["ts"])
    # cost of guard rejections: everything after the first rejected present, and recipes dropped by it
    if rej:
        t0 = rej[0]["ts"]
        row["after_first_rejection_s"] = round(sum((e.get("latency_ms") or 0) for e in kids if e["ts"] >= t0) / 1000, 2)
        first_ids = set(((rej[0].get("input") or {}).get("ids")) or []) | {x.split(":")[0] for x in rej[0]["output"]["rejected"] if x.startswith("r_")} | set(rej[0]["output"].get("accepted") or [])
        final = set()
        for e in pres:
            final |= set((e.get("output") or {}).get("presented") or [])
        row["dropped_after_rejection"] = len({i for i in first_ids if i.startswith("r_")} - final) if final else None
    else:
        row["after_first_rejection_s"], row["dropped_after_rejection"] = 0.0, None
    row["rejection_reasons"] = ";".join(sorted({REASON(x) for e in rej for x in e["output"]["rejected"]}))
    row["tool_errors"] = sum(1 for e in tools if (e.get("output") or {}).get("errors") or (e.get("output") or {}).get("error"))
    row["stop_events"] = sum(1 for e in ev if e["stage"] == "stop")
    row["step_limit_hit"] = row["decisions"] >= 12
    # latency breakdown (direct children only)
    b = collections.defaultdict(float)
    for e in kids:
        if e.get("latency_ms") is None:
            continue
        k = e["stage"]
        if k == "tool":
            k = "tool:" + tool_name(e)
        b[k] += e["latency_ms"] / 1000
    row["breakdown_s"] = {k: round(v, 3) for k, v in sorted(b.items())}
    row["child_sum_gap_s"] = round((row["wall_s"] or 0) - sum(b.values()), 2) if row["wall_s"] else None
    return row


def REASON(x):
    if "as fact, but that requirement is unresolved" in x: return "soft_requirement_stated_as_fact"
    if "restriction is not confirmed for this recipe" in x: return "diet_claim_unconfirmed_card"
    if "restriction is not confirmed on every card" in x: return "diet_claim_unconfirmed_message"
    if "must be ONE short sentence" in x: return "format_length"
    if "no check result" in x: return "no_current_check"
    if "single/only gap" in x: return "gap_overclaim"
    return "other"


def period(sid):
    hm = sid.split("_")[1][:4]      # session ids are local time (America/Los_Angeles), HHMM
    return "A_before_1320_quality_pass" if hm < "1320" else ("B_1320_1900" if hm < "1900" else "C_after_1900")


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    i = p * (len(xs) - 1)
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 3)


def summarise(rows):
    done = [r for r in rows if r["complete"] and r["wall_s"]]
    agentic = [r for r in done if r["decisions"] > 0]
    def stat(k, rs=agentic):
        v = [r[k] for r in rs if r[k] is not None]
        return {"n": len(v), "median": q(v, .5), "p90": q(v, .9), "mean": round(statistics.mean(v), 4) if v else None,
                "max": max(v) if v else None}
    rej_turns = [r for r in agentic if r["present_rejected"]]
    agg = collections.defaultdict(float)
    for r in agentic:
        for k, v in r["breakdown_s"].items():
            agg[k] += v
    tot = sum(agg.values())
    return {
        "scope": "development sessions (not an evaluation set); success is NOT scored here",
        "sessions": len({r["session"] for r in rows}), "turn_dirs": len(rows),
        "incomplete_turns": [f'{r["session"]}/{r["turn"]}' for r in rows if not r["complete"]],
        "agentic_turns": len(agentic),
        "non_agentic_turns": len(done) - len(agentic),
        "code_rev_recorded": sum(1 for r in rows if r["code_rev"]),
        "models": sorted({m for r in rows for m in r["models"].split(";") if m}),
        "wall_s": stat("wall_s"), "model_calls": stat("model_calls"), "decisions": stat("decisions"),
        "tool_calls": stat("tool_calls"), "corpus_searches": stat("t_search_corpus"),
        "web_searches_tool": stat("t_search_web"), "web_search_external": stat("web_search_external"),
        "cost_usd": stat("cost_usd"), "max_context_in_tokens": stat("max_context_in"),
        "repeated_tool_calls": {"turns_with_any": sum(1 for r in agentic if r["repeated_tool_calls"]),
                                "total": sum(r["repeated_tool_calls"] for r in agentic), "of_turns": len(agentic)},
        "presentation_rejection": {"turns_with_rejection": len(rej_turns), "of_turns": len(agentic),
                                   "recovered_same_turn": sum(1 for r in rej_turns if r["present_accepted_after_rejection"]),
                                   "rejected_present_calls": sum(r["present_rejected"] for r in rej_turns)},
        "tool_errors": {"turns_with_any": sum(1 for r in agentic if r["tool_errors"]),
                        "total": sum(r["tool_errors"] for r in agentic)},
        "step_limit_hit": sum(1 for r in agentic if r["step_limit_hit"]),
        "stop_events": sum(r["stop_events"] for r in agentic),
        "guard_rejection_cost": {"seconds_after_first_rejection_total": round(sum(r["after_first_rejection_s"] for r in rej_turns), 1),
                                 "share_of_all_turn_time": round(sum(r["after_first_rejection_s"] for r in rej_turns) / max(1e-9, sum(r["wall_s"] for r in agentic)), 3),
                                 "turns_dropping_a_recipe_after_rejection": sum(1 for r in rej_turns if r["dropped_after_rejection"]),
                                 "reason_turns": dict(collections.Counter(x for r in rej_turns for x in r["rejection_reasons"].split(";") if x))},
        "by_period": {p: {"turns": len(g), "wall_s_median": q([r["wall_s"] for r in g], .5), "wall_s_p90": q([r["wall_s"] for r in g], .9),
                          "decisions_median": q([r["decisions"] for r in g], .5), "cost_median": q([r["cost_usd"] for r in g], .5),
                          "turns_with_rejection": sum(1 for r in g if r["present_rejected"])}
                      for p in sorted({r["period"] for r in agentic}) for g in [[r for r in agentic if r["period"] == p]]},
        "latency_share": {k: {"s": round(v, 1), "share": round(v / tot, 3)} for k, v in
                          sorted(agg.items(), key=lambda kv: -kv[1])},
        "child_sum_gap_s_max_abs": max((abs(r["child_sum_gap_s"]) for r in agentic if r["child_sum_gap_s"] is not None), default=None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sdir in sorted(p for p in runs.iterdir() if p.is_dir()):
        for tdir in sorted(sdir.glob("turn_*"), key=lambda p: int(p.name.split("_")[1])):
            ev, res = load_turn(tdir)
            rows.append(analyse_turn(sdir.name, tdir, ev, res))
    (out / "per_turn.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    flat = [{k: v for k, v in r.items() if k != "breakdown_s"} for r in rows]
    with (out / "per_turn.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    sel = []
    for tp in sorted(runs.glob("*/select_*/trace.jsonl")):
        ev = [json.loads(l) for l in tp.read_text().splitlines() if l.strip()]
        irs = [e for e in ev if e["stage"] == "recipe_ir"]
        calls = [e for e in irs if (e.get("meta") or {}).get("kind") == "llm"]
        final = [e for e in irs if (e.get("meta") or {}).get("kind") in ("code", "cache")]
        sel.append({"session": tp.parent.parent.name, "selection": tp.parent.name,
                    "ir_model_calls": len(calls),
                    "first_attempt": ("cache reuse" if not calls else
                                      ("ok" if calls[0]["summary"].startswith("Recipe IR extract ok") else calls[0]["summary"].replace("Recipe IR ", "")[:70])),
                    "final": (final[-1]["summary"].replace("Recipe IR result: ", "").replace("Recipe IR ", "") if final else "unknown"),
                    # total IR time: the final result event's latency, else the "(N s in all)" note; overlapping per-call times are not summed
                    "ir_s": (round(final[-1]["latency_ms"] / 1000, 1) if final and final[-1].get("latency_ms") else
                             (float(re.search(r"\(([\d.]+)s in all\)", final[-1]["summary"]).group(1))
                              if final and re.search(r"\(([\d.]+)s in all\)", final[-1]["summary"]) else None)) if calls else 0.0,
                    "ir_cost_usd": round(sum(e.get("cost_usd") or 0 for e in calls), 6),
                    "handoff": next((e["summary"].split(":")[1].split(";")[0].strip() for e in ev if e["stage"] == "handoff"), None)})
    (out / "selections.json").write_text(json.dumps(sel, indent=1))
    s = summarise(rows)
    s["selections"] = sel
    (out / "metrics_dev_sessions.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
