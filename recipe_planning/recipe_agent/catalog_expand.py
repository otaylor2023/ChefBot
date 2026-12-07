"""Grow the local recipe catalog in a staging directory, then merge it through one writer.

Reuses catalog.py's sitemap reader, robots.txt check, LiveFetcher and JSON-LD parser. Differences from
`catalog build`:
  * writes ONLY to a staging dir (default runs/catalog_expand/), never to catalog/entries.jsonl;
  * the staging dir is seeded with every URL already in the live catalog or its tried.json, and skips them;
  * roundup pages are rejected (see classify);
  * each saved entry carries retrieval provenance (job id, sitemap, HTTP status, final URL, user agent);
  * every attempt is logged with its outcome: saved, duplicate, invalid (no usable Recipe JSON-LD), roundup, failed.
Duplicates are decided by URL or by identical recipe content (ingredients + instructions), never by title alone:
two different recipes may share a name.

No LLM calls and no search API: only sitemap and page fetches to the configured SITES, one request per `delay`.
Every write to catalog/ goes through catalog.writer_lock(), the same file lock the chat's discovery writer uses.

python -m recipe_agent.catalog_expand run     [--target 500] [--staging DIR] [--delay 1.0]
python -m recipe_agent.catalog_expand status  [--staging DIR]
python -m recipe_agent.catalog_expand cleanup --quarantine URL [...] [--reason TEXT]   # dedup + quarantine, audited
python -m recipe_agent.catalog_expand merge   [--staging DIR]   # single writer, dedups against the LIVE catalog
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.parse
import urllib.robotparser
from collections import Counter
from pathlib import Path
from .catalog import CAT, ENTRIES, SITES, _get, _text, sitemap_urls, writer_lock
from .extract import image_url
from .web import UA, LiveFetcher

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGING = ROOT / "runs" / "catalog_expand"
TRIED = CAT / "tried.json"
QUARANTINE = CAT / "quarantine.jsonl"
AUDIT = CAT / "audit.jsonl"
DISCOVERED = ROOT / "runs" / "corpus" / "discovered.jsonl"     # the chat's saved web discoveries
LISTICLE = re.compile(r"\brecipes\b|\bideas\b|\bways to\b|round-?up|\bfavou?rites\b|^\s*\d{2,}\s+(?!minutes?\b|min\b|second)", re.I)
# a "recipe" whose steps point the reader at other recipes is a roundup wearing a Recipe card
# ("choose components from the list above and arrange" is an assembly recipe, so the bare phrase is not enough)
POINTER_STEPS = re.compile(r"in each post|each (recipe|post) (link|below|above)|follow the [\w\s]*instructions? in each|"
                           r"select the [\w\s-]*recipes?\b|click (on )?(the|each) (link|recipe)", re.I)


def norm(u: str) -> str:
    """URL key for dedup: scheme/host case, trailing slash, query and fragment do not make a new recipe."""
    u = u.strip().split("#")[0].split("?")[0]
    return re.sub(r"^https?://", "https://", u, flags=re.I).rstrip("/").lower()


def _steps_text(v) -> list[str]:
    if isinstance(v, str):
        return [re.sub(r"<[^>]+>", " ", v)]
    if isinstance(v, list):
        return [t for x in v for t in _steps_text(x)]
    if isinstance(v, dict):
        if v.get("itemListElement"):
            return _steps_text(v["itemListElement"])
        return _steps_text(v.get("text") or v.get("name") or "")
    return []


def fingerprint(node: dict) -> str:
    """Identity of the recipe CONTENT: normalized ingredients + instruction text."""
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s/.]", "", str(s).lower())).strip()
    ings = [clean(i) for i in (node.get("recipeIngredient") or [])]
    steps = [clean(t) for t in _steps_text(node.get("recipeInstructions"))]
    return hashlib.sha256(json.dumps([ings, steps]).encode()).hexdigest()[:16]


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _recipe_nodes(node, out: list) -> list:
    if isinstance(node, list):
        for n in node:
            _recipe_nodes(n, out)
    elif isinstance(node, dict):
        t = node.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            out.append(node)
            return out                                # do not look for recipes inside a recipe's own steps
        for k in ("@graph", "mainEntity", "itemListElement", "item"):
            if k in node:
                _recipe_nodes(node[k], out)
    return out


def _is_type(node, name: str) -> bool:
    t = node.get("@type") if isinstance(node, dict) else None
    return t == name or (isinstance(t, list) and name in t)


def recipe_links(node, page_url: str) -> int:
    """How many OTHER pages a top-level ItemList links to. Only ItemList nodes outside any Recipe are read, and only
    elements that carry a URL to a different page count, so a recipe's own ingredients (strings), HowToStep /
    HowToSection instructions (inside the Recipe) and BreadcrumbList never count."""
    if isinstance(node, list):
        return sum(recipe_links(x, page_url) for x in node)
    if not isinstance(node, dict) or _is_type(node, "Recipe"):
        return 0
    n = 0
    if _is_type(node, "ItemList"):
        for el in node.get("itemListElement") or []:
            if not isinstance(el, dict) or _is_type(el, "HowToStep") or _is_type(el, "HowToSection"):
                continue
            item = el.get("item") if isinstance(el.get("item"), dict) else {}
            u = el.get("url") or item.get("url") or item.get("@id") or (el.get("item") if isinstance(el.get("item"), str) else None)
            if isinstance(u, str) and u.startswith("http") and norm(u) != norm(page_url):
                n += 1
    for k in ("@graph", "mainEntity"):
        if k in node:
            n += recipe_links(node[k], page_url)
    return n


def classify(body: str, url: str = "") -> tuple[str, dict | None, str, dict]:
    """-> (outcome, recipe node, reason, flags). outcome is saved | invalid | roundup."""
    blocks = []
    for raw in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', body, re.S | re.I):
        try:
            blocks.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    recipes = [r for b in blocks for r in _recipe_nodes(b, [])]
    names = {_text(r.get("name")).lower() for r in recipes}
    links = sum(recipe_links(b, url) for b in blocks)
    full = [r for r in recipes if r.get("recipeIngredient") and r.get("recipeInstructions")]
    if len(names) > 1:
        return "roundup", None, f"{len(names)} distinct Recipe nodes", {}
    if not full:
        if links >= 3:
            return "roundup", None, f"ItemList linking {links} other pages and no full Recipe", {}
        return "invalid", None, ("no Recipe JSON-LD" if not recipes else "Recipe node lacks ingredients/instructions"), {}
    node = full[0]
    title = _text(node.get("name"))
    if LISTICLE.search(title):
        return "roundup", None, f"listicle title: {title[:60]}", {}
    steps = " ".join(_steps_text(node.get("recipeInstructions")))
    if POINTER_STEPS.search(steps):
        return "roundup", None, f"steps point to other recipes: {POINTER_STEPS.search(steps).group(0)!r}", {}
    flags = {"page_lists_other_pages": links} if links >= 3 else {}   # kept: one real recipe + a related list
    return "saved", node, "", flags


def _log(staging: Path, rec: dict) -> None:
    with (staging / "attempts.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _attempted(staging: Path) -> set[str]:
    # attempts judged by the first version's broader ItemList rule are retried under the link-based rule
    return {norm(a["url"]) for a in _read_jsonl(staging / "attempts.jsonl")
            if not (a.get("outcome") == "roundup" and a.get("reason", "").startswith("ItemList of"))}


def run(staging: Path, target: int = 500, delay: float = 1.0) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    job = staging.name + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    seed_p = staging / "seed_known_urls.json"
    if not seed_p.exists():                         # snapshot of what the live catalog knew when the job began
        live = {norm(e["url"]) for e in _read_jsonl(ENTRIES)}
        tried = {norm(u) for u in json.loads(TRIED.read_text())} if TRIED.exists() else set()
        seed_p.write_text(json.dumps(sorted(live | tried)))
    known = set(json.loads(seed_p.read_text())) | _attempted(staging)
    staged = staging / "entries.jsonl"
    staged_rows = _read_jsonl(staged)
    saved_by_site = Counter(e["site"] for e in staged_rows)
    live_rows = _read_jsonl(ENTRIES)
    live_by_site = Counter(e["site"] for e in live_rows)
    fps = {fingerprint(e["jsonld"]): e["url"] for e in live_rows + staged_rows}
    counts = Counter()
    queues: dict[str, list[str]] = {}
    for host in SITES:
        try:
            rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
            rp.parse(_get(f"https://{host}/robots.txt").splitlines())
            time.sleep(delay)
            allowed = [u for u in sitemap_urls(host) if rp.can_fetch(UA, u)]
        except Exception as e:
            print(f"{host}: skipped ({type(e).__name__}: {str(e)[:80]})", flush=True)
            continue
        random.Random(f"expand:{host}").shuffle(allowed)
        q, seen = [], set()
        for u in allowed:
            k = norm(u)
            if k in known or k in seen:
                counts["skipped_known"] += 1
                continue
            seen.add(k)
            q.append(u)
        queues[host] = q
        need = max(0, target - live_by_site[host] - saved_by_site[host])
        print(f"{host}: {len(allowed)} allowed, {live_by_site[host]} live, {saved_by_site[host]} staged, "
              f"need {need}, {len(q)} untried in queue", flush=True)
    print(f"skipped (already in catalog/tried/attempted): {counts['skipped_known']}", flush=True)
    fetcher = LiveFetcher()
    n = 0
    with staged.open("a") as out:
        while any(queues.values()):
            for host in list(queues):
                if not queues[host] or live_by_site[host] + saved_by_site[host] >= target:
                    queues[host] = []
                    continue
                url = queues[host].pop(0)
                r = fetcher.fetch(url)
                rec = {"url": url, "site": host, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "status": r.status, "job": job}
                if not r.body:
                    outcome, node, reason, flags = "failed", None, r.error or "empty body", {}
                else:
                    outcome, node, reason, flags = classify(r.body, url)
                    if outcome == "saved":
                        fp = fingerprint(node)
                        if r.final_url and norm(r.final_url) != norm(url) and norm(r.final_url) in known:
                            outcome, reason = "duplicate", f"redirects to known {r.final_url}"
                        elif fp in fps:
                            outcome, reason = "duplicate", f"same ingredients+instructions as {fps[fp]}"
                        else:
                            fps[fp] = url
                            e = {"url": url, "site": host, "title": _text(node.get("name")) or url,
                                 "image": image_url(node.get("image")), "description": _text(node.get("description"))[:300],
                                 "retrieved_at": rec["at"], "sha256": hashlib.sha256(r.body.encode()).hexdigest(),
                                 "content_fingerprint": fp, "jsonld": node,
                                 "provenance": {"job": job, "method": "sitemap + robots.txt + schema.org Recipe JSON-LD",
                                                "sitemap": SITES[host][0], "http_status": r.status,
                                                "final_url": r.final_url or url, "user_agent": UA, **flags}}
                            out.write(json.dumps(e) + "\n")
                            out.flush()
                            saved_by_site[host] += 1
                known.add(norm(url))
                if r.final_url:
                    known.add(norm(r.final_url))
                rec.update(outcome=outcome, reason=reason, **({"flags": flags} if flags else {}))
                _log(staging, rec)
                counts[outcome] += 1
                n += 1
                print(f"{outcome[:4]} {r.status or '-'} {url}" + (f"  ({reason})" if reason else ""), flush=True)
                if n % 50 == 0:
                    print(f"== progress {n} attempts: {dict((k, v) for k, v in counts.items() if k != 'skipped_known')}"
                          f" staged by site {dict(saved_by_site)}", flush=True)
                time.sleep(delay)
    summary = {"job": job, "attempts_this_run": n, **counts, "staged_by_site": dict(saved_by_site),
               "live_by_site_at_start": dict(live_by_site), "target_per_site": target}
    (staging / "summary.json").write_text(json.dumps(summary, indent=1))
    print("DONE " + json.dumps(summary), flush=True)


def status(staging: Path) -> None:
    att = _read_jsonl(staging / "attempts.jsonl")
    last = {}
    for a in att:                                     # a retried URL counts once, by its latest outcome
        last[norm(a["url"])] = a
    staged = _read_jsonl(staging / "entries.jsonl")
    print(json.dumps({"attempts": len(att), "urls": len(last), "outcomes": dict(Counter(a["outcome"] for a in last.values())),
                      "staged": len(staged), "staged_by_site": dict(Counter(e["site"] for e in staged)),
                      "merged": (staging / "merged.json").exists()}, indent=1))


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)                            # readers see the old file or the new one, never half


def _audit(rows: list[dict]) -> None:
    with AUDIT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _backup(text: str, tag: str) -> Path:
    b = CAT / "backups" / f"entries.{tag}.{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_text(text)
    return b


def cleanup(quarantine_urls: list[str], reason: str) -> dict:
    """Under the writer lock: drop exact-duplicate URL lines (first kept) and move the named entries to
    catalog/quarantine.jsonl (full entry kept). Every action is one line in catalog/audit.jsonl."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    qset = {norm(u) for u in quarantine_urls}
    with writer_lock():
        text = ENTRIES.read_text()
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        keep, audit, first = [], [], {}
        for i, e in enumerate(rows):
            k = norm(e["url"])
            if k in qset:
                with QUARANTINE.open("a") as f:
                    f.write(json.dumps({"url": e["url"], "reason": reason, "at": now, "entry": e}) + "\n")
                audit.append({"at": now, "action": "quarantine", "url": e["url"], "title": e.get("title"),
                              "line": i + 1, "reason": reason, "to": str(QUARANTINE.relative_to(ROOT))})
                continue
            if k in first:
                same = rows[first[k]].get("sha256") == e.get("sha256") and rows[first[k]]["jsonld"] == e["jsonld"]
                audit.append({"at": now, "action": "drop_duplicate_url", "url": e["url"], "line": i + 1,
                              "kept_line": first[k] + 1, "identical_content": same, "sha256": e.get("sha256"),
                              "retrieved_at": e.get("retrieved_at")})
                continue
            first[k] = i
            keep.append(e)
        missing = sorted(qset - {norm(e["url"]) for e in rows})
        if audit:
            backup = _backup(text, "before_cleanup")
            _atomic_write(ENTRIES, "".join(json.dumps(e) + "\n" for e in keep))
            for a in audit:
                a["backup"] = str(backup.relative_to(ROOT))
            _audit(audit)
    res = {"before": len(rows), "after": len(keep), "actions": audit, "quarantine_urls_not_found": missing}
    print(json.dumps(res, indent=1))
    return res


def merge(staging: Path) -> dict:
    """The single writer: under the lock, re-read the LIVE catalog (and quarantine and the chat's discoveries),
    skip staged entries whose URL or recipe content is already there, replace entries.jsonl atomically."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with writer_lock():
        live_text = ENTRIES.read_text() if ENTRIES.exists() else ""
        live = [json.loads(l) for l in live_text.splitlines() if l.strip()]
        urls = {norm(e["url"]): "live catalog" for e in live}
        urls.update({norm(q["url"]): "quarantine" for q in _read_jsonl(QUARANTINE)})
        # a chat discovery of the same URL is NOT a reason to skip: the catalog copy has the full JSON-LD, and the
        # chat corpus already prefers a catalog entry over a discovery with the same URL. Counted for the report.
        disc = {norm(d["url"]) for d in _read_jsonl(DISCOVERED)}
        fps = {fingerprint(e["jsonld"]): e["url"] for e in live}
        staged = _read_jsonl(staging / "entries.jsonl")
        add, dups = [], []
        for e in staged:
            k, fp = norm(e["url"]), e.get("content_fingerprint") or fingerprint(e["jsonld"])
            if k in urls:
                dups.append({"url": e["url"], "why": f"URL already in {urls[k]}"})
            elif fp in fps:
                dups.append({"url": e["url"], "why": f"same ingredients+instructions as {fps[fp]}"})
            else:
                urls[k], fps[fp] = "this merge", e["url"]
                add.append(e)
        backup = _backup(live_text, "before_merge")
        if add:
            _atomic_write(ENTRIES, live_text.rstrip("\n") + ("\n" if live_text.strip() else "")
                          + "".join(json.dumps(e) + "\n" for e in add))
        tried = set(json.loads(TRIED.read_text())) if TRIED.exists() else set()
        _atomic_write(TRIED, json.dumps(sorted(tried | {a["url"] for a in _read_jsonl(staging / "attempts.jsonl")})))
        after = _read_jsonl(ENTRIES)
        res = {"at": now, "live_before": len(live), "staged": len(staged), "added": len(add),
               "duplicate_at_merge": len(dups), "duplicates": dups,
               "added_also_chat_discoveries": sum(1 for e in add if norm(e["url"]) in disc), "live_after": len(after),
               "unique_urls_after": len({norm(e["url"]) for e in after}),
               "by_site_after": dict(Counter(e["site"] for e in after)), "backup": str(backup.relative_to(ROOT))}
        _audit([{"at": now, "action": "merge", "staging": str(staging), "added": len(add), "duplicates": len(dups),
                 "live_before": len(live), "live_after": len(after), "backup": res["backup"]}])
        (staging / "merged.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "duplicates"}, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "cleanup", "merge"])
    ap.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--quarantine", nargs="*", default=[])
    ap.add_argument("--reason", default="confirmed roundup")
    a = ap.parse_args()
    {"run": lambda: run(a.staging, a.target, a.delay), "status": lambda: status(a.staging),
     "cleanup": lambda: cleanup(a.quarantine, a.reason), "merge": lambda: merge(a.staging)}[a.cmd]()
