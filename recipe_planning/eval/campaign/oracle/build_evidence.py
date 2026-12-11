"""Attach verbatim source evidence to the independent labels (no checker, no model, no network).

    python3 -I eval/campaign/oracle/build_evidence.py            # from recipe_planning/

Reads labels_review12.yaml and the local catalog; writes evidence_review12.json:
  - per labelled recipe: the catalog entry's sha256, its title, every ingredient line matching each requirement's
    pattern, and the published field a requirement names (totalTime, fiberContent, ...);
  - per case with a `scan`: the full-catalog scan result (so 'not in the catalog' / 'only one page' is checkable).
It never imports recipe_agent: the evidence must not depend on the code it is used to judge.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RP = HERE.parent.parent.parent                       # recipe_planning/


def _dur(s):
    m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", s or "") if isinstance(s, str) else None
    if not m or not any(m.groups()):
        return None
    d, h, mi = (int(x or 0) for x in m.groups())
    return d * 1440 + h * 60 + mi


def _num(v):
    m = re.search(r"[\d.]+", str(v or ""))
    return float(m.group()) if m else None


def published(e, field):
    j = e["jsonld"]
    if field == "totalTime":
        return {"totalTime": j.get("totalTime"), "minutes": _dur(j.get("totalTime"))}
    if field == "recipeYield":
        return {"recipeYield": j.get("recipeYield")}
    if field == "recipeCategory":
        return {"recipeCategory": j.get("recipeCategory"), "title": e["title"]}
    n = j.get("nutrition") or {}
    return {field: n.get(field), "value": _num(n.get(field)), "servingSize": n.get("servingSize"), "recipeYield": j.get("recipeYield")}


def main(out=HERE / "evidence_review12.json"):
    labels = yaml.safe_load((HERE / "labels_review12.yaml").read_text())
    cat_path = RP / labels["catalog"]
    raw = cat_path.read_bytes()
    entries = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    by_url = {e["url"]: e for e in entries}
    res = {"catalog_sha256": hashlib.sha256(raw).hexdigest()[:12], "catalog_entries": len(entries),
           "labels_sha256": hashlib.sha256((HERE / "labels_review12.yaml").read_bytes()).hexdigest()[:12],
           "author": "claude (agent-authored; not reviewed by Jack)", "cases": {}}
    missing = []
    for cid, c in labels["cases"].items():
        reqs = c.get("requirements") or {}
        rows = []
        for r in c.get("recipes") or []:
            e = by_url.get(r["url"])
            if not e:
                missing.append(r["url"])
                continue
            ev = {}
            for k, q in reqs.items():
                if q.get("pattern"):
                    ev[k] = [l for l in e["jsonld"].get("recipeIngredient") or [] if re.search(q["pattern"], l, re.I)]
                if q.get("field"):
                    ev[k] = published(e, q["field"])
            unknown_keys = set(r["verdict"]) - set(reqs)
            if unknown_keys:
                raise SystemExit(f"{cid} {r['url']}: verdict for undefined requirement(s) {sorted(unknown_keys)}")
            rows.append({"url": r["url"], "title": e["title"], "entry_sha256": e.get("sha256", "")[:12],
                         "evidence": ev, "verdict": r["verdict"], "overall": r["overall"], "note": r.get("note")})
        out_c = {"requirements": reqs, "feasible": c.get("feasible"), "best_achievable": c.get("best_achievable"),
                 "recipes": rows}
        if cid == "F-RET-01":
            pat = re.compile(r"doro|\bwat\b|\bwot\b|berbere|niter", re.I)
            out_c["scan_result"] = [{"title": e["title"], "url": e["url"]} for e in entries
                                    if pat.search(e["title"] + " " + " ".join(map(str, e["jsonld"].get("recipeIngredient") or [])))]
        if cid == "F-TAG-02":
            hits = []
            for e in entries:
                p = _num((e["jsonld"].get("nutrition") or {}).get("proteinContent"))
                t = _dur(e["jsonld"].get("totalTime"))
                if p is not None and p >= 60 and t is not None and t <= 15:
                    hits.append({"title": e["title"], "url": e["url"], "protein_g": p, "minutes": t})
            out_c["scan_result"] = hits
        res["cases"][cid] = out_c
    if missing:
        raise SystemExit("labelled URLs not in the catalog: " + ", ".join(missing))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"wrote {out} ({sum(len(c['recipes']) for c in res['cases'].values())} labelled recipes, catalog {res['catalog_sha256']})")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:2]))
