"""After a run: list the shown cards that have no independent label yet, with their source evidence only.

    python3 -I eval/campaign/oracle/label_sheet.py eval/campaign/runs/<run> [<run> ...] > /tmp/sheet.md

The sheet is BLIND to the application: it shows each page's ingredient lines, total time, yield and nutrition from
the catalog, and the case's labelling rules, but never the card's constraint status, badge, tags or prose. Labels
are then appended to run_labels.jsonl as
    {"case": "<labels key>", "url": ..., "verdict": {<requirement>: meets|violates|unknown}, "author": ..., "note": ...}
and the run is re-scored offline (`python -m recipe_agent campaign score <run>`). Does not import recipe_agent.
"""
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RP = HERE.parent.parent.parent


def main(*run_dirs: Path):
    labels = yaml.safe_load((HERE / "labels_review12.yaml").read_text())["cases"]
    rl = HERE / "run_labels.jsonl"
    done = {(r["case"], r["url"]) for r in map(json.loads, filter(None, rl.read_text().splitlines()))} if rl.exists() else set()
    cases = {c["id"]: c for c in yaml.safe_load((RP / "eval/campaign/cases/review_12.yaml").read_text())["cases"]}
    cat = {e["url"]: e for e in map(json.loads, filter(None, (RP / "catalog/entries.jsonl").read_text().splitlines()))}
    todo = {}
    recs = [json.loads(l) for d in run_dirs for l in (d / "records.jsonl").read_text().splitlines() if l.strip()]
    for rec in recs:
        case = cases.get(rec["case_id"]) or {}
        o = case.get("oracle")
        if not o:
            continue
        key = o.get("labels", case["id"])
        known = {r["url"] for r in labels.get(key, {}).get("recipes") or []}
        for st in o.get("steps") or {}:
            step = next((s for s in rec.get("steps", []) if s["step"] == int(st)), None) or {}
            for c in ((step.get("result") or {}).get("cards") or []):
                u = c.get("url")
                if u and u not in known and (key, u) not in done:
                    todo.setdefault(key, {})[u] = c.get("title")
    for key, urls in todo.items():
        print(f"## {key}\n")
        for r, q in (labels[key].get("requirements") or {}).items():
            print(f"- **{r}**: {q['rule']}")
        for u, title in urls.items():
            e = cat.get(u)
            print(f"\n### {title}\n{u}\n")
            if not e:
                print("(not in the catalog: label from the saved page under the run's corpus directory)")
                continue
            j = e["jsonld"]
            print(f"totalTime {j.get('totalTime')} | yield {j.get('recipeYield')} | category {j.get('recipeCategory')}")
            print("nutrition " + json.dumps(j.get("nutrition") or {}, ensure_ascii=False))
            for line in j.get("recipeIngredient") or []:
                print(f"- {line}")
        print()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
