"""Real-source evaluation: real recipe pages, hand-written expected dietary verdicts, the checker run once.

python -m recipe_agent real-source fetch   fetch eval/real_source/urls.txt -> captures/ (git-ignored) + manifest.json
python -m recipe_agent real-source show    print each captured page's extracted ingredient lines (for labeling)
python -m recipe_agent real-source eval    compare the checker with eval/real_source/labels.yaml -> results/<ts>/

Labels are written from the ingredient lines BEFORE the checker is run on them, and each records who supplied and who
reviewed it. Pages are never edited. Results separate:
  retrieval failure   page not fetched (HTTP error, blocked)          -> no verdict possible
  extraction failure  fetched, but no ingredient list could be read   -> no verdict possible
  false pass          checker pass, label fail or unknown             (the dangerous error)
  false rejection     checker fail, label pass
  unknowns            checker unknown: correct (label unknown), over-cautious (label pass), conflict-not-caught (label fail)
Only the dietary dimension is scored: it is the one a page alone decides (kitchen and profile do not enter).
"""
from __future__ import annotations
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import yaml
from .checks import DIET, diet_verdict
from .extract import build_candidate
from .web import LiveFetcher, normalize_url

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "eval" / "real_source"
CAP = D / "captures"


def _key(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode()).hexdigest()[:16]


def _urls() -> list[str]:
    return [u.strip() for u in (D / "urls.txt").read_text().splitlines() if u.strip() and not u.startswith("#")]


def fetch() -> dict:
    CAP.mkdir(parents=True, exist_ok=True)
    f = LiveFetcher()
    man = {"note": "Page bodies are kept locally in captures/ (git-ignored). Review them before sharing.", "pages": []}
    for url in _urls():
        r = f.fetch(url)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        body = r.body or ""
        (CAP / f"{_key(url)}.json").write_text(json.dumps({"url": url, "status": r.status, "error": r.error,
                                                           "content_type": r.content_type, "final_url": r.final_url,
                                                           "retrieved_at": ts, "body": body}))
        man["pages"].append({"url": url, "http_status": r.status, "error": r.error, "retrieved_at": ts,
                             "sha256": hashlib.sha256(body.encode()).hexdigest() if body else None,
                             "bytes": len(body.encode())})
        print(f"{r.status or '-':>4} {len(body):>8} {url}" + (f"  ERROR {r.error}" if r.error else ""))
        time.sleep(1.0)                         # be polite to the sites
    (D / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def _candidate(url: str):
    p = CAP / f"{_key(url)}.json"
    if not p.exists():
        return None, "not captured"
    c = json.loads(p.read_text())
    if c.get("error") or not c.get("body"):
        return None, f"retrieval failure: {c.get('error') or 'empty body'}"
    cand = build_candidate(url, c["body"], content_type=c.get("content_type") or "text/html", found_by=["real_source"])
    if not cand.ingredients:
        return None, "extraction failure: " + (cand.extraction_errors[0] if cand.extraction_errors else "no ingredients")
    return cand, None


def show() -> None:
    for url in _urls():
        cand, err = _candidate(url)
        print(f"\n## {url}")
        if err:
            print(f"   {err}")
            continue
        print(f"   {cand.title}  (source {cand.source_kind}, {len(cand.ingredients)} ingredient lines)")
        for i in cand.ingredients:
            print(f"   - {i.raw}" + ("   [optional]" if i.optional else ""))


def evaluate_labels(out_root: Path | None = None) -> Path:
    labels = yaml.safe_load((D / "labels.yaml").read_text())
    rows = []
    for case in labels["cases"]:
        cand, err = _candidate(case["url"])
        row = {"id": case["id"], "url": case["url"], "diet": case["diet"], "category": case["category"],
               "expected": case["expected"], "label_by": case["label_by"], "reviewed_by": case.get("reviewed_by")}
        if err:
            row.update(got=None, outcome="retrieval_failure" if err.startswith(("retrieval", "not captured"))
                       else "extraction_failure", detail=err)
            rows.append(row)
            continue
        per = []
        for i in cand.ingredients:
            if i.optional:
                continue
            v, why, _ = diet_verdict(case["diet"], i.raw, None, i.name)
            per.append((v, i.raw, why))
        got = "fail" if any(v == "fail" for v, _, _ in per) else ("unknown" if any(v == "unknown" for v, _, _ in per)
                                                                   else "pass")
        exp = case["expected"]
        if got == exp:
            outcome = "correct" if got != "unknown" else "unknown_correct"
        elif got == "pass":
            outcome = "false_pass"
        elif got == "fail":
            outcome = "false_rejection" if exp == "pass" else "fail_where_unknown_expected"
        else:
            outcome = "unknown_over_cautious" if exp == "pass" else "unknown_conflict_not_caught"
        row.update(got=got, outcome=outcome, title=cand.title,
                   checker_reasons=[f"{v}: {raw} -> {why}" for v, raw, why in per if v != "pass"][:6])
        rows.append(row)
    c = Counter(r["outcome"] for r in rows)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], Counter())[r["outcome"]] += 1
    out = (out_root or D / "results") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_case.json").write_text(json.dumps(rows, indent=1))
    L = [f"# Real-source evaluation ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"{len(rows)} cases over {len({r['url'] for r in rows})} real pages (`eval/real_source/urls.txt`), diet rules "
         f"`{DIET['version']}`, extraction = deterministic (JSON-LD ingredient lines; no model). Dietary verdict only.",
         f"Labels: supplied by {dict(Counter(r['label_by'] for r in rows))}; reviewed by "
         f"{dict(Counter(str(r['reviewed_by']) for r in rows))}.", "",
         "| outcome | count |", "|---|---|"]
    order = ["correct", "unknown_correct", "false_pass", "false_rejection", "fail_where_unknown_expected",
             "unknown_over_cautious", "unknown_conflict_not_caught", "retrieval_failure", "extraction_failure"]
    L += [f"| {k.replace('_', ' ')} | {c.get(k, 0)} |" for k in order]
    L += ["", "By category:", ""] + [f"- **{k}**: " + ", ".join(f"{o.replace('_', ' ')} {n}" for o, n in v.items())
                                     for k, v in sorted(by_cat.items())]
    L += ["", "## Every case", "", "| id | diet | category | expected | got | outcome | label by / reviewed by | why (checker) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        why = r.get("detail") or "; ".join(r.get("checker_reasons", []))[:220]
        L.append(f"| {r['id']} | {r['diet']} | {r['category']} | {r['expected']} | {r['got'] or '-'} | "
                 f"**{r['outcome'].replace('_', ' ')}** | {r['label_by']} / {r['reviewed_by'] or 'not reviewed'} | "
                 f"{why.replace('|', '/')} |")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))
    return out


def main(cmd: str) -> None:
    {"fetch": fetch, "show": show, "eval": evaluate_labels}[cmd]()
