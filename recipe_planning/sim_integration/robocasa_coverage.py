"""RoboCasa coverage of the recipe corpus under a profile, with the SAME check the chat uses (robocasa_bridge.quick_check:
the page's ingredient list and step sentences -> recipe_ir/to_robocasa.convert). No model call.

    python sim_integration/robocasa_coverage.py --profile chefbot_robocasa [--out runs/coverage_<profile>.json]

Reports how many recipes pass (no blocker), and which blockers stop the rest (grouped by kind and subject), so a
capability can be chosen by how many dishes it unlocks. A pass here is "profile-compatible from page text", not
"executed": only a RoboCasa run with its final-state check says a dish was cooked.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _bucket(b: dict) -> str:
    """A blocker as a capability bucket: what would have to exist for it to go away."""
    why, subj = b["why"].lower(), b["subject"].lower()
    if b["kind"] == "ingredient":
        if "liquid" in why:
            return "liquid: " + _word(subj, ("water", "milk", "cream", "stock", "broth", "wine", "vinegar", "juice", "sauce", "syrup"))
        if "no ingredient of this recipe" in why:
            return "no RoboCasa food at all"
        return "no model: " + _name(b)
    if b["kind"] == "action":
        return "action: " + why.split(":")[0]
    return f"{b['kind']}: {subj}"


def _word(text: str, words) -> str:
    return next((w for w in words if re.search(rf"\b{w}\b", text)), "other")


def _name(b: dict) -> str:
    m = re.search(r"no RoboCasa model for '([^']+)'", b["why"])
    return (m.group(1) if m else b["subject"]).lower()[:40]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="chefbot_robocasa")
    ap.add_argument("--kitchen", default=None, help="kitchen fixture (default: the profile's name)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from recipe_agent import orchestrator as O
    from recipe_agent import robocasa_bridge as RB
    O.STATE_ROOT = Path(tempfile.mkdtemp(prefix="coverage_"))
    s = O.Session.new(kitchen=a.kitchen or a.profile, profile=a.profile)
    from recipe_agent.contracts import MealRequest
    global REQ
    REQ = MealRequest(id="coverage", text="", assumptions=["coverage census: no request, capability only"])
    entries = s.corpus.entries[: a.limit or None]
    rows, buckets, by_status = [], collections.Counter(), collections.Counter()
    single = collections.Counter()       # recipes blocked by exactly one bucket
    errors = collections.Counter()
    for e in entries:
        c = s.corpus.candidate(e["url"])
        if c is None:
            continue
        q = RB.quick_check(s, c, req=REQ, full=True)
        bl = q.get("all_blockers") or q["blockers"]
        bks = sorted({_bucket(b) for b in bl})
        for k in bks:
            buckets[k] += 1
        if len(bks) == 1:
            single[bks[0]] += 1
        by_status[q["status"]] += 1
        if q.get("error"):
            errors[q["error"][:80]] += 1
        rows.append({"url": e["url"], "title": c.title, "status": q["status"], "n_blockers": q["n_blockers"],
                     "buckets": bks, "adaptations": q.get("adaptations"), "n_steps": len(c.steps)})
    out = {"profile": a.profile, "recipes": len(rows), "status": dict(by_status),
           "errors": errors.most_common(10), "blocked_by_exactly_one": single.most_common(40), "bucket_counts": buckets.most_common(60), "rows": rows}
    path = Path(a.out or HERE.parent / "runs" / f"coverage_{a.profile}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"{a.profile}: {len(rows)} recipes; {dict(by_status)}")
    print("errors:", errors.most_common(5))
    print("blocked by exactly one capability:", single.most_common(15))
    print("most common blockers:", buckets.most_common(25))
    print("->", path)


if __name__ == "__main__":
    main()
