"""Manually explored regression cases, kept apart from the untouched evaluation sets (eval/scenarios.yaml,
eval/heldout.yaml). A case freezes one interesting run: the question, the kitchen snapshot, the capability profile,
any scenario assumptions, the source recording, the actual result, and the behaviour Jack expects. Failures are
saved as readily as successes: a case whose actual result differs from the expectation stays a FAILING case until
the agent changes, and the runner says so.

eval/manual_cases/<case_id>/
  case.json        question, followups, snapshot, profile, scenario, mode/extraction, expected, actual
  recording/       cache/ (live search + pages + model responses) for runs; candidates.json for every case
  result.json, trace.jsonl   the run as it was when saved

python -m recipe_agent cases            replay every case offline and compare with its expectation
"""
from __future__ import annotations
import json
import re
import shutil
import time
from pathlib import Path
from .agent import Budget, recheck_candidates, run_agent
from .capability import load_profile
from .contracts import CapabilityProfile, KitchenSnapshot, MealRequest
from .web import make_providers

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval" / "manual_cases"
FIXTURES = ROOT / "fixtures" / "web"


def _labels(res: dict) -> dict[str, str]:
    return {r["candidate_id"]: r["label"] for r in res["recommendations"]}


def _summary(res: dict) -> dict:
    titles = {k: v["title"] for k, v in res["candidates"].items()}
    return {"status": res["status"], "labels": _labels(res), "titles": titles, "shortlist": res["shortlist"]}


def write_manifest(d: Path) -> dict:
    """Shareable summary of a case: source URLs, retrieval timestamps, content hashes, expected and actual outcomes.
    No page text and no model output (those stay in recording/, which is git-ignored and kept locally for replay)."""
    import hashlib
    case = json.loads((d / "case.json").read_text())
    ts = {}
    traces = [d / "trace.jsonl"]
    if case.get("parent_run"):                    # a recheck has no fetches of its own: use the run it came from
        traces.append(ROOT / "runs" / "ui" / case["parent_run"] / "trace.jsonl")
    for tp in [t for t in traces if t.exists()]:
        for line in tp.read_text().splitlines():
            e = json.loads(line)
            if e["stage"] == "fetch" and isinstance(e.get("input"), dict) and e["input"].get("url"):
                ts.setdefault(e["input"]["url"], e["ts"])
    sources = []
    for f in sorted((d / "recording" / "cache" / "pages").glob("*.json")):
        p = json.loads(f.read_text())
        sources.append({"url": p["url"], "final_url": p.get("final_url"), "http_status": p.get("status"),
                        "error": p.get("error"), "retrieved_at": p.get("retrieved_at") or ts.get(p["url"]),
                        "sha256": hashlib.sha256(p.get("body", "").encode()).hexdigest() if p.get("body") else None,
                        "bytes": len(p.get("body", "").encode())})
    llm = sorted((d / "recording" / "cache" / "llm").glob("*.meta.json"))
    m = {"case": case["id"], "name": case["name"], "question": case["question"], "kind": case["kind"],
         "mode": case["mode"], "extraction": case["extraction"],
         "scenario": [a for v in (case.get("scenario") or {}).values() for a in v.get("assumptions", [])],
         "expected": case["expected"], "actual": {"status": case["actual"]["status"],
                                                  "labels": {case["actual"]["titles"].get(k, k): v
                                                             for k, v in case["actual"]["labels"].items()}},
         "matches_expectation_at_save": case["matches_expectation_at_save"],
         "sources": sources, "recorded_model_responses": len(llm),
         "note": "Page captures and model responses are kept locally (recording/, git-ignored) for replay. Review "
                 "them for sensitive content before sharing."}
    (d / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


def save_case(run_dir: Path, name: str, expected: dict, meta: dict | None = None, cases_dir: Path = CASES) -> Path:
    """expected: {"status": str | None, "labels": {candidate_id: label}, "notes": str, "author": "jack"|"claude"}.
    Only what the author stated is stored as an expectation; an unset field is not checked. A saved expectation is
    never rewritten by code: a case that fails stays failing until the agent's behaviour changes."""
    res = json.loads((run_dir / "result.json").read_text())
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "case"
    cid = f"{time.strftime('%Y%m%d_%H%M%S')}_{slug}"
    d = cases_dir / cid
    (d / "recording").mkdir(parents=True)
    meta = meta or {}
    if (run_dir / "cache").is_dir():
        shutil.copytree(run_dir / "cache", d / "recording" / "cache")
    (d / "recording" / "candidates.json").write_text(json.dumps(res["candidates"], indent=1))
    for f in ("result.json", "trace.jsonl"):
        if (run_dir / f).exists():
            shutil.copy(run_dir / f, d / f)
    for f in sorted(run_dir.glob("handoff_*.json")):
        shutil.copy(f, d / f.name)
    actual = _summary(res)
    author = expected.get("author") or "jack"
    if author not in ("jack", "claude"):
        raise ValueError("expectation author must be 'jack' or 'claude'")
    exp = {"status": expected.get("status") or None,
           "labels": {k: v for k, v in (expected.get("labels") or {}).items() if v},
           "notes": expected.get("notes", ""), "author": author,
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    case = {
        "id": cid, "name": name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "origin": "manual exploration (UI); not part of the evaluation sets",
        "kind": "recheck" if res.get("parent_run") else "run",
        "question": res["request"]["text"], "followups": res["request"].get("history", []),
        "request": res["request"], "snapshot": res["snapshot"], "profile": res["profile"],
        "scenario": res.get("scenario"), "strategy": res["strategy"], "budget": res["budget"],
        "providers": res["providers"], "mode": meta.get("mode", "fixture"),
        "extraction": res["providers"].get("extract"), "source_run": res["run_id"], "parent_run": res.get("parent_run"),
        "expected": exp, "actual": actual, "matches_expectation_at_save": compare(exp, actual)["ok"],
    }
    (d / "case.json").write_text(json.dumps(case, indent=1))
    write_manifest(d)
    return d


def compare(expected: dict, actual: dict) -> dict:
    diffs = []
    if expected.get("status") and expected["status"] != actual["status"]:
        diffs.append(f"status: expected {expected['status']}, got {actual['status']}")
    for cid, lab in (expected.get("labels") or {}).items():
        got = actual["labels"].get(cid)
        if got != lab:
            t = actual.get("titles", {}).get(cid, cid)
            diffs.append(f"{t}: expected {lab}, got {got}")
    return {"ok": not diffs, "diffs": diffs}


def replay_case(d: Path, out_dir: Path) -> dict:
    """Re-run a case offline: a recheck re-evaluates its recorded candidates; a run replays its recorded sources
    (fixture web, or the live recording with recorded model responses). Never reaches the network."""
    case = json.loads((d / "case.json").read_text())
    req = MealRequest.model_validate(case["request"])
    snap = KitchenSnapshot.model_validate(case["snapshot"])
    prof = CapabilityProfile.model_validate(case["profile"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if case["kind"] == "recheck":
        parent = {"run_id": case["parent_run"] or case["source_run"], "strategy": case["strategy"],
                  "budget": case["budget"], "providers": case["providers"], "recommendations": [],
                  "candidates": json.loads((d / "recording" / "candidates.json").read_text())}
        res, _ = recheck_candidates(parent, req, snap, prof, run_dir=out_dir, run_id=out_dir.name)
    else:
        interp = None
        cache = d / "recording" / "cache"
        ext = str(case.get("extraction") or "")
        if (cache / "llm").is_dir():
            from .llm import RecordedInterpreter
            interp = RecordedInterpreter(cache / "llm")
        elif ext == "replay":
            from .llm import gold_replay_interpreter
            interp = gold_replay_interpreter(ROOT)
        elif ext.startswith(("openrouter:", "gpt", "openai:", "ollama:")):
            return {"error": "run used a model but no model responses were recorded"}
        if case["mode"] == "fixture":
            search, fetcher = make_providers("fixture", FIXTURES)
        else:
            if not (cache / "searches.json").exists():
                return {"error": "no source recording saved for this live run"}
            search, fetcher = make_providers("replay", FIXTURES, replay_dir=cache)
        b = Budget(**{k: v for k, v in case["budget"].items() if k in Budget.__dataclass_fields__})
        b.max_wall_s = max(b.max_wall_s, 600)          # replay is offline; wall time is not the variable under test
        res, _ = run_agent(req, snap, prof, search, fetcher, strategy=case["strategy"], budget=b,
                           interpreter=interp, run_dir=out_dir, run_id=out_dir.name)
    actual = _summary(res.to_json())
    return {"actual": actual, "vs_expected": compare(case["expected"], actual),
            "reproduces_saved": actual["labels"] == case["actual"]["labels"] and actual["status"] == case["actual"]["status"]}


def list_cases(cases_dir: Path = CASES) -> list[dict]:
    out = []
    for f in sorted(cases_dir.glob("*/case.json"), reverse=True):
        c = json.loads(f.read_text())
        out.append({k: c[k] for k in ("id", "name", "created_at", "question", "kind", "mode", "extraction",
                                      "matches_expectation_at_save")} | {"notes": c["expected"].get("notes", ""),
                                                                         "author": c["expected"].get("author", "?"),
                                                                         "scenario": bool(c.get("scenario"))})
    return out


def run_cases(cases_dir: Path = CASES) -> int:
    rows = []
    for f in sorted(cases_dir.glob("*/case.json")):
        d = f.parent
        r = replay_case(d, ROOT / "runs" / "cases" / d.name)
        r["author"] = json.loads(f.read_text())["expected"].get("author", "?")
        rows.append((d.name, r))
    if not rows:
        print(f"no manual cases in {cases_dir}")
        return 0
    bad = 0
    for author in ("jack", "claude", "?"):
        group = [(n, r) for n, r in rows if r["author"] == author]
        if not group:
            continue
        print(f"\n== expectations written by {author} ==")
        nbad = 0
        for name, r in group:
            if "error" in r:
                nbad += 1
                print(f"ERROR   {name}: {r['error']}")
                continue
            ok = r["vs_expected"]["ok"]
            nbad += not ok
            print(f"{'PASS' if ok else 'FAIL':7s} {name}  (reproduces saved run: {r['reproduces_saved']})")
            for x in r["vs_expected"]["diffs"]:
                print(f"          {x}")
        print(f"{len(group) - nbad}/{len(group)} meet {author}'s expectation (failing cases are kept on purpose)")
        bad += nbad
    return bad
