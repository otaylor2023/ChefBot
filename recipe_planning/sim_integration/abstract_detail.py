"""Detailed-plan check of recipes under the ABSTRACT cooking profile, through the chat's own path: a conversation with
the chefbot_robocasa_abstract setup, Session.select (Recipe IR: a paid model call unless cached), then
robocasa_bridge.map_selection (recipe_ir/to_robocasa.convert). Prints, per recipe, every step as the converter
classified it (kept physical / abstract / note / blocked), the ingredient mapping, the labelled adaptations and the
blockers, and writes runs/abstract_detail.json.

    python sim_integration/abstract_detail.py URL [URL ...]
    python sim_integration/abstract_detail.py --reuse SID     # re-convert that conversation's choices (no model call)

A pass here is "detailed-plan compatible", not "executed": only a RoboCasa run's final-state check says the dish
was made.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

PROFILE = "chefbot_robocasa_abstract"


def main(argv=None):
    urls = (argv if argv is not None else sys.argv[1:])
    from recipe_agent import orchestrator as O
    from recipe_agent import robocasa_bridge as RB
    from recipe_agent.contracts import MealRequest

    reuse = urls[1] if urls[:1] == ["--reuse"] else None
    if reuse:
        s = O.Session.load(reuse)
        urls = [s.s["known"][p.name[len("handoff_"):-5]] for p in sorted(s.dir.glob("handoff_*.json"))]
    else:
        s = O.Session.new(kitchen=PROFILE, profile=PROFILE)
    s.req = MealRequest(id="abstract-detail", text="", assumptions=["detailed check: no request, capability only"])
    out = []
    for url in urls:
        c = s.corpus.candidate(url)
        if c is None:
            out.append({"url": url, "error": "not in the catalog"})
            continue
        s.s["known"][c.id] = c.url
        s.save()
        sel = (json.loads((s.dir / f"selection_{c.id}.json").read_text()) if reuse else s.select(c.id))
        row = {"url": url, "title": c.title, "cid": c.id, "sid": s.s["id"],
               "eligibility": sel.get("eligibility"), "recipe_ir": sel.get("recipe_ir")}
        try:
            conv = RB.map_selection(s.s["id"], c.id)
        except ValueError as e:
            row["error"] = str(e)
            out.append(row)
            continue
        a = conv["adapted"]
        row.update(compatible=a["compatible"], job=conv.get("job_name"),
                   steps=[{k: st.get(k) for k in ("id", "text", "operations", "status", "note")} for st in conv["steps"]],
                   mapping=[{k: m.get(k) for k in ("line", "how", "kind", "item")} for m in conv["mapping"]],
                   adaptations=a["adaptations"], blockers=a["blockers"], abstract=conv.get("abstract"))
        out.append(row)
        print(f"\n=== {c.title}  ({url})\n  compatible: {a['compatible']}   job: {conv.get('job_name')}")
        for st in row["steps"]:
            print(f"  [{st['status']:8}] {st['id']} {','.join(st.get('operations') or [])}: {(st['text'] or '')[:90]}"
                  + (f"  -- {st['note'][:90]}" if st.get("note") else ""))
        for m in row["mapping"]:
            print(f"  ingredient [{m['how']:9}] {(m['line'] or '')[:50]} -> {m.get('kind') or m.get('item') or ''}")
        for x in a["adaptations"]:
            print(f"  adaptation {x['kind']}: {x['subject']}: {x['change'][:110]}")
        for b in a["blockers"]:
            print(f"  BLOCKER {b['kind']}: {b['subject']}: {b['why'][:110]}")
    (HERE.parent / "runs" / "abstract_detail.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\nconversation {s.s['id']}; wrote runs/abstract_detail.json")


if __name__ == "__main__":
    main()
