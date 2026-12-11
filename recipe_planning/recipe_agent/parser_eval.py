"""Parser comparison: the rule parser vs the model parser on eval/parser_cases/cases.yaml.

Order, enforced by code:
  1. Jack reviews every case in the browser (/review). A review is stored with the case's hash, so editing a case
     afterwards makes its review stale. Code never writes a review on anyone's behalf.
  2. `parser-eval freeze` (refuses unless all 24 cases carry a current 'agree' review by jack) records the hashes of
     the cases, the model configuration and system prompt, and this scoring module in FREEZE.json.
  3. `parser-eval run --approve-spend <usd>` (refuses unless FREEZE.json matches the files exactly) runs the rule
     parser once and the model parser `repeats` times per case, under a hard spend cap, records every raw
     response, and scores. `parser-eval score <results dir>` re-scores recorded responses offline.

Scores (per arm), each counted separately:
  missed hard / missed soft / missed (force unclear)   a stated requirement not captured
  invented                                              a constraint the request does not state
  hard read as soft (dangerous) / soft read as hard     force mistakes
  scope mistakes                                        hard constraints/unsupported attributed to the wrong person
  unsupported missed / unsupported replaced by a proxy  "halal" not captured, or captured as a nearby checkable rule
  servings mistakes
Capture is reported apart from downstream support: whether the checker can verify what was captured (a diet rule),
only weakly (an ingredient word for a diet), or not at all (unsupported -> must block with a question or be stated
as unchecked).
"""
from __future__ import annotations
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
import yaml
from .contracts import MealRequest
from .request import merge_parsed, parse_request

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "eval" / "parser_cases"
CASES = D / "cases.yaml"
REVIEWS = D / "reviews.json"
FREEZE = D / "FREEZE.json"
REPEATS = 3
CAP_USD = 0.50
EST_USD_PER_CALL = 0.0015

# capture equivalences: an ingredient exclusion stands for the diet (captured), but the checker is weaker with it
EQUIV = {"pork_free": "pork", "egg_free": "egg", "dairy_free": "dairy", "shellfish_free": "shellfish",
         "gluten_free": "gluten", "nut_free": "nut"}


# ------------------------------------------------------------------ cases and reviews
def case_sha(case: dict) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def load_cases() -> list[dict]:
    return yaml.safe_load(CASES.read_text())["cases"]


def load_reviews() -> dict:
    return json.loads(REVIEWS.read_text()) if REVIEWS.exists() else {}


def review_status(case: dict, reviews: dict) -> dict:
    r = reviews.get(case["id"])
    if not r:
        return {"state": "not reviewed"}
    state = "stale (case changed after review)" if r.get("case_sha") != case_sha(case) else r["verdict"]
    return {**r, "state": state}


def record_review(case_id: str, verdict: str, note: str, reviewer: str) -> dict:
    """Called only by the review page when Jack clicks. verdict: agree | disagree."""
    if verdict not in ("agree", "disagree") or reviewer != "jack":
        raise ValueError("verdict must be agree|disagree, reviewer jack")
    case = next(c for c in load_cases() if c["id"] == case_id)
    reviews = load_reviews()
    reviews[case_id] = {"reviewed_by": reviewer, "verdict": verdict, "note": note.strip()[:1000],
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "case_sha": case_sha(case)}
    REVIEWS.write_text(json.dumps(reviews, indent=1))
    return reviews[case_id]


# ------------------------------------------------------------------ normalizing parser output
def _scope_labels(req: MealRequest, ids: list[str]) -> list[str]:
    g = {x.id: x.label.lower() for x in req.guests}
    return [g.get(i, i) for i in ids]


def normalize(req: MealRequest) -> dict:
    from .request_llm import _norm_value
    placeholder = {u.constraint_id for u in req.unsupported if u.constraint_id}
    cons = []
    for c in req.constraints:
        if c.id in placeholder:
            continue
        kind = "require_ingredient" if c.kind == "protein" else c.kind
        cons.append({"kind": kind, "value": _norm_value(kind, c.value), "force": c.force,
                     "scope": _scope_labels(req, c.scope)})
    uns = [{"text": u.text, "force": u.force, "scope": _scope_labels(req, u.scope)} for u in req.unsupported]
    return {"constraints": cons, "unsupported": uns, "servings": req.servings,
            "blocking": [q.question for q in req.clarifications if q.blocking], "assumptions": req.assumptions}


def _vmatch(exp: str, got: str) -> bool:
    return exp == "*" or exp == got


def _find(e: dict, cons: list[dict]) -> tuple[dict | None, bool]:
    """-> (matched constraint, weaker_downstream)."""
    for g in cons:
        if g["kind"] == e["kind"] and _vmatch(str(e["value"]), g["value"]):
            return g, False
    if e["kind"] == "diet" and e["value"] in EQUIV:
        for g in cons:
            if g["kind"] == "exclude_ingredient" and g["value"] == EQUIV[e["value"]]:
                return g, True
    return None, False


def _scope_ok(exp: str, got: list[str]) -> bool:
    exp = (exp or "shared").lower()
    if exp in ("shared", "me"):
        return all(s in ("shared", "me") for s in got)
    return any(exp in s for s in got)


# ------------------------------------------------------------------ scoring
def score_case(case: dict, out: dict | None) -> dict:
    """out = normalize(MealRequest) or None (the parser failed)."""
    s = {"id": case["id"], "missed_hard": [], "missed_soft": [], "missed_either": [], "invented": [],
         "hard_as_soft": [], "soft_as_hard": [], "scope": [], "unsupported_missed": [], "unsupported_proxy": [],
         "unsupported_not_blocking": [], "servings": None, "weaker_downstream": [], "failed": out is None}
    if out is None:
        s["exact"] = False
        return s
    cons, used = out["constraints"], []
    for force in ("hard", "soft", "either"):
        for e in case.get(force) or []:
            g, weak = _find(e, cons)
            label = f"{e['kind']}:{e['value']}"
            if g is None:
                s[f"missed_{force}"].append(label)
                continue
            used.append(id(g))
            if weak:
                s["weaker_downstream"].append(f"{label} captured as exclude_ingredient:{g['value']} (word match only)")
            if force == "hard" and g["force"] == "soft":
                s["hard_as_soft"].append(label)
            if force == "soft" and g["force"] == "hard":
                s["soft_as_hard"].append(label)
            if force in ("hard", "either") and not _scope_ok(e.get("scope"), g["scope"]):
                s["scope"].append(f"{label}: expected {e.get('scope')}, got {g['scope']}")
    for t in case.get("tolerated") or []:
        g, _ = _find(t, cons)
        if g is not None and id(g) not in used:
            if t.get("force") and g["force"] != t["force"]:
                continue                                      # wrong force on a tolerated item: left as invented
            used.append(id(g))
    for u in case.get("unsupported") or []:
        rx = re.compile(u["match"], re.I)
        hit = next((x for x in out["unsupported"] if rx.search(x["text"])), None)
        if hit is None:
            # captured as a checkable constraint instead (a proxy such as plain vegetarian for pescatarian)?
            proxy = [f"{g['kind']}:{g['value']}" for g in cons if id(g) not in used and rx.search(g["value"])]
            proxy += [f"{m['kind']}:{m['value']}" for m in case.get("must_not") or [] if _find(m, cons)[0] is not None]
            s["unsupported_missed"].append(u["match"])
            s["unsupported_proxy"] += sorted(set(proxy))
            continue
        if u["force"] == "hard" and hit["force"] == "soft":
            s["hard_as_soft"].append(f"unsupported:{u['match']}")
        if u["force"] in ("hard", "either") and not _scope_ok(u.get("scope"), hit["scope"]):
            s["scope"].append(f"unsupported:{u['match']}: expected {u.get('scope')}, got {hit['scope']}")
        if hit["force"] == "hard" and not any(rx.search(q) for q in out["blocking"]):
            s["unsupported_not_blocking"].append(u["match"])
    s["invented"] = [f"{g['kind']}:{g['value']} ({g['force']})" for g in cons if id(g) not in used]
    if case.get("servings") != out["servings"]:
        s["servings"] = f"expected {case.get('servings')}, got {out['servings']}"
    s["exact"] = not any(s[k] for k in ("missed_hard", "missed_soft", "missed_either", "invented", "hard_as_soft",
                                        "soft_as_hard", "scope", "unsupported_missed", "unsupported_proxy",
                                        "unsupported_not_blocking")) and s["servings"] is None
    return s


def signature(out: dict | None) -> str:
    if out is None:
        return "FAILED"
    return json.dumps({"c": sorted((c["kind"], c["value"], c["force"], tuple(sorted(c["scope"]))) for c in out["constraints"]),
                       "u": sorted((u["text"].lower(), u["force"]) for u in out["unsupported"]), "s": out["servings"]})


METRICS = ["missed_hard", "missed_soft", "missed_either", "invented", "hard_as_soft", "soft_as_hard", "scope",
           "unsupported_missed", "unsupported_proxy", "unsupported_not_blocking", "weaker_downstream"]


def aggregate(scores: list[dict]) -> dict:
    a = {k: sum(len(s[k]) for s in scores) for k in METRICS}
    a["servings"] = sum(1 for s in scores if s["servings"])
    a["failed_parses"] = sum(1 for s in scores if s["failed"])
    a["exact"] = sum(1 for s in scores if s["exact"])
    a["n"] = len(scores)
    return a


# ------------------------------------------------------------------ freeze and run
def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def current_hashes() -> dict:
    from . import request_llm as RL
    return {"cases": _sha_file(CASES), "model_config": hashlib.sha256(json.dumps(RL.CONFIG, sort_keys=True).encode()).hexdigest()[:16],
            "system_prompt": hashlib.sha256(RL.SYSTEM.encode()).hexdigest()[:16],
            "model_parser_code": _sha_file(Path(RL.__file__)), "scoring_code": _sha_file(Path(__file__)),
            "rule_parser_code": _sha_file(ROOT / "recipe_agent" / "request.py"), "repeats": REPEATS, "cap_usd": CAP_USD}


def freeze() -> dict:
    cases, reviews = load_cases(), load_reviews()
    bad = [(c["id"], review_status(c, reviews)["state"]) for c in cases if review_status(c, reviews)["state"] != "agree"]
    if bad:
        raise SystemExit("cannot freeze: every case needs a current 'agree' review by jack. Pending: "
                         + ", ".join(f"{i} ({s})" for i, s in bad))
    from . import request_llm as RL
    f = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "hashes": current_hashes(), "model_config": RL.CONFIG,
         "reviews": {c["id"]: reviews[c["id"]] for c in cases},
         "estimate_usd": round(len(cases) * REPEATS * EST_USD_PER_CALL, 3)}
    FREEZE.write_text(json.dumps(f, indent=1))
    return f


def run(approve_spend: float, out_root: Path | None = None) -> Path:
    if not FREEZE.exists():
        raise SystemExit("not frozen: run `parser-eval freeze` after the review")
    f = json.loads(FREEZE.read_text())
    if f["hashes"] != current_hashes():
        diff = [k for k in f["hashes"] if f["hashes"][k] != current_hashes().get(k)]
        raise SystemExit(f"FREEZE.json does not match the current files ({', '.join(diff)}): nothing run")
    if approve_spend < f["estimate_usd"] or approve_spend > CAP_USD:
        raise SystemExit(f"--approve-spend must be between the estimate ${f['estimate_usd']} and the cap ${CAP_USD}")
    from .request_llm import LLMRequestParser
    out = (out_root or D / "results") / time.strftime("%Y%m%d_%H%M%S")
    parser = LLMRequestParser(record_dir=out / "raw", cap_usd=approve_spend)
    rows = []
    for c in load_cases():
        row = {"id": c["id"], "question": c["question"], "rules": normalize(parse_request(c["question"])), "model": []}
        for _ in range(REPEATS):
            try:
                rec = parser.raw_call(c["question"])
            except RuntimeError as e:                 # spend cap: stop calling, score what exists
                row["model"].append({"error": str(e), "raw": None})
                continue
            row["model"].append({k: rec.get(k) for k in ("raw", "error", "served", "input_tokens", "output_tokens",
                                                         "cost_usd", "latency_s")})
        rows.append(row)
    (out / "responses.json").write_text(json.dumps(rows, indent=1))
    score_dir(out)
    return out


def _model_out(question: str, rec: dict) -> dict | None:
    from .request_llm import parse_json, to_request
    if rec.get("error") or not rec.get("raw"):
        return None
    try:
        return normalize(to_request(question, parse_json(rec["raw"])))
    except Exception:
        return None


def score_dir(out: Path) -> dict:
    """Score recorded responses (offline). Writes REPORT.md and scores.json."""
    from .request_llm import parse_json, to_request
    cases = {c["id"]: c for c in load_cases()}
    rows = json.loads((out / "responses.json").read_text())
    arms = {"rules": [], "model": [], "merged": []}
    per_case = []
    for row in rows:
        c = cases[row["id"]]
        rs = score_case(c, row["rules"])
        arms["rules"].append(rs)
        ms, merged, sigs = [], [], []
        for rec in row["model"]:
            mo = _model_out(c["question"], rec)
            ms.append(score_case(c, mo))
            sigs.append(signature(mo))
            if mo is not None:
                mr = merge_parsed(parse_request(c["question"]), to_request(c["question"], parse_json(rec["raw"])))
                merged.append(score_case(c, normalize(mr)))
            else:
                merged.append(score_case(c, None))
        arms["model"] += ms
        arms["merged"] += merged
        per_case.append({"id": c["id"], "rules": rs, "model": ms, "merged": merged,
                         "distinct_model_outputs": len(set(sigs)), "model_pass_all": bool(ms) and all(m["exact"] for m in ms)})
    calls = [r for row in rows for r in row["model"]]
    summary = {k: aggregate(v) for k, v in arms.items()}
    summary["consistency"] = {"cases": len(per_case),
                              "identical_across_repeats": sum(1 for p in per_case if p["distinct_model_outputs"] == 1),
                              "pass_all_repeats": sum(1 for p in per_case if p["model_pass_all"])}
    summary["usage"] = {"calls": len(calls), "errors": sum(1 for r in calls if r.get("error")),
                        "cost_usd": round(sum(r.get("cost_usd") or 0 for r in calls), 5),
                        "latency_s": round(sum(r.get("latency_s") or 0 for r in calls), 1),
                        "served": sorted({str(r.get("served")) for r in calls if r.get("served")})}
    (out / "scores.json").write_text(json.dumps({"summary": summary, "per_case": per_case}, indent=1))
    L = [f"# Parser comparison ({out.name})", "",
         "Rule parser once; model parser x" + str(REPEATS) + " (each repeat scored); merged = rules + model additions.", "",
         "| metric | rules | model (all repeats) | merged |", "|---|---|---|---|"]
    for k in ["exact", "missed_hard", "missed_soft", "missed_either", "invented", "hard_as_soft", "soft_as_hard", "scope",
              "unsupported_missed", "unsupported_proxy", "unsupported_not_blocking", "servings", "failed_parses",
              "weaker_downstream"]:
        L.append(f"| {k.replace('_', ' ')} | {summary['rules'][k]} / {summary['rules']['n']} | {summary['model'][k]} / "
                 f"{summary['model']['n']} | {summary['merged'][k]} / {summary['merged']['n']} |")
    cs = summary["consistency"]
    L += ["", f"Consistency: {cs['identical_across_repeats']}/{cs['cases']} cases gave identical model output on every "
              f"repeat; {cs['pass_all_repeats']}/{cs['cases']} were exact on every repeat (pass^{REPEATS}).",
          f"Usage: {summary['usage']}", "", "## Per case", "",
          "| id | rules | model repeats | distinct outputs |", "|---|---|---|---|"]

    def brief(s):
        if s["failed"]:
            return "FAILED"
        bits = [f"{k}: {', '.join(map(str, s[k]))}" for k in METRICS if s[k] and k != "weaker_downstream"]
        if s["servings"]:
            bits.append(f"servings {s['servings']}")
        return "exact" if s["exact"] else "; ".join(bits)
    for p in per_case:
        L.append(f"| {p['id']} | {brief(p['rules'])} | " + " ‖ ".join(brief(m) for m in p["model"]) +
                 f" | {p['distinct_model_outputs']} |")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:22]))
    return summary


def main(cmd: str, approve_spend: float | None = None, results: str | None = None) -> None:
    if cmd == "status":
        reviews = load_reviews()
        for c in load_cases():
            print(f"{c['id']}  {review_status(c, reviews)['state']:<12} {c['question']}")
        print("frozen:", FREEZE.exists())
    elif cmd == "freeze":
        print(json.dumps(freeze()["hashes"], indent=1))
    elif cmd == "run":
        if approve_spend is None:
            raise SystemExit("--approve-spend is required")
        print(run(approve_spend))
    elif cmd == "score":
        score_dir(Path(results))
