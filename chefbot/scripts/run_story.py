"""A run told as a story, for the live viewer's Story view: what was asked, the recipe found, how it was mapped onto the
kitchen, the plan, each robot action placed on the video's clock, and the result checked on the true kitchen.

Built only from files the run already writes (nothing new is logged):
  the job (runs/<run>/job.yaml, else chefbot/jobs/web_<dish>.yaml): goal, prompt (the recipe's title), source (url,
    swapped, left out), the kitchen's objects and the success rules;
  the find run (recipe_planning/runs/find/<run>/): recipe.meta.json (title, url, yield, times) and kitchen_map.json
    (each recipe item, the kind it maps to and why); for a past run it is found through runs/cook/*/summary.json;
  runs/<run>/: end.json (the plan as it ended, the final kitchen, totals, the success check), run.jsonl (action
    records: step, the agent's reasoning, the result), video_marks.json (turn -> second in video.mp4).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml


def _load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _yaml(p: Path | None) -> dict:
    if not p or not p.exists():
        return {}
    try:
        return yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError:
        return {}


def find_dir_for(run: Path | None, roots: list[Path]) -> Path | None:
    """The recipe search behind a run, from the cook summaries that name it."""
    if not run:
        return None
    for root in roots:
        for s in (root / "cook").glob("*/summary.json") if (root / "cook").exists() else []:
            d = _load(s, {}) or {}
            if d.get("run") and Path(d["run"]).name == run.name and d.get("find_run"):
                p = Path(d["find_run"])
                if p.exists():
                    return p
    return None


def _title_from_prompt(prompt: str) -> str | None:
    """The job prompt is 'Cook this recipe ...\\n\\n<title>\\n\\nIngredients ...'."""
    paras = [p.strip() for p in (prompt or "").split("\n\n") if p.strip()]
    return paras[1].splitlines()[0].strip() if len(paras) > 1 and len(paras[1].splitlines()[0]) < 90 else None


def _plain(rule: str) -> str:
    """'(cracked_)?egg(_\\d+)?: cook state = set' -> 'egg: cook state = set'."""
    s = re.sub(r"\([^)]*\)[?*]?", "", rule)
    s = s.replace("\\w+", "any").replace("\\", "")
    return re.sub(r"\s+", " ", s).strip()


def _name_re(rule: str) -> re.Pattern | None:
    head = rule.split(":", 1)[0].strip()
    try:
        return re.compile(rf"^{head}$")
    except re.error:
        return None


def build_story(run: Path | None, job: Path | None, find: Path | None, typed: str | None) -> dict:
    start = (_load(run / "start.json", {}) or {}) if run else {}
    run_job = run / "job.yaml" if run else None
    if not (run_job and run_job.exists()):  # older runs kept no copy: the job file they name (it may have changed since)
        run_job = job or (Path(start["task_file"]) if start.get("task_file") else None)
    j = _yaml(run_job)
    end = (_load(run / "end.json", {}) or {}) if run else {}
    env = (start or {}).get("env") or ("robocasa" if j.get("robocasa") else "symbolic")
    sec = j.get(env) or j.get("robocasa") or j.get("symbolic") or {}
    src = j.get("source") or {}

    # the recipe
    meta = _load(find / "recipe.meta.json", {}) if find else {}
    recipe = None
    if meta or src or j.get("prompt"):
        recipe = {"title": (meta or {}).get("title") or _title_from_prompt(j.get("prompt") or ""),
                  "url": (meta or {}).get("url") or src.get("url"),
                  "serves": (meta or {}).get("recipeYield"), "time": (meta or {}).get("totalTime")}
        if not recipe["title"] and not recipe["url"]:
            recipe = None

    # recipe items -> this kitchen's objects
    here = {str(o.get(k)).replace("_", " ") for o in sec.get("objects") or [] for k in ("category", "kind", "name") if o.get(k)}
    km = _load(find / "kitchen_map.json", {}) if find else {}
    items = []
    for it in (km or {}).get("items") or []:
        kind = it.get("kind")
        row = {"recipe": it.get("recipe"), "kind": kind, "why": it.get("why"), "served": bool(it.get("served"))}
        if kind is None:
            row["fate"] = "left out"
        elif here and kind not in here:
            row["fate"] = "not needed here"
            if kind == "egg cracker":
                row["why"] = "the robot cracks the egg itself (crack tool), no cracker needed"
        else:
            row["fate"] = "used"
        items.append(row)
    for r in (km or {}).get("refused") or []:
        items.append({"recipe": r.get("recipe"), "kind": None, "why": r.get("problem"), "fate": "left out"})
    if not items and src:
        for s in src.get("swapped") or []:
            a, _, b = s.partition(" -> ")
            items.append({"recipe": a, "kind": b, "why": None, "fate": "used" if not here or b in here else "not needed here"})
        for s in src.get("left_out") or []:
            items.append({"recipe": s, "kind": None, "why": None, "fate": "left out"})

    # the plan, and when each step ran
    live = end.get("live_plan") or {}
    actions = []
    if run and (run / "run.jsonl").exists():
        for line in (run / "run.jsonl").read_text().splitlines():
            if '"kind": "action"' in line:
                try:
                    actions.append(json.loads(line))
                except ValueError:
                    pass
    if not live and run:
        pj = _load(run / "planner.json", {}) or {}
        live = pj.get("plan") or {}
    marks = {m["turn"]: m["s"] for m in ((_load(run / "video_marks.json", {}) or {}).get("marks") or [])} if run else {}
    beats = []
    for a in actions:
        res = a.get("result") or {}
        msg = res.get("message") if isinstance(res, dict) else str(res)
        beats.append({"turn": a.get("turn"), "s": marks.get(a.get("turn")), "step": a.get("step"), "tool": a.get("tool"),
                      "say": (a.get("reasoning") or "").strip(), "did": msg or "", "ok": bool(isinstance(res, dict) and res.get("success")),
                      "t": a.get("t")})
    steps = []
    for st in live.get("steps") or []:
        mine = [b for b in beats if b["step"] == st.get("id")]
        steps.append({"id": st.get("id"), "goal": st.get("goal"), "status": st.get("status"),
                      "first": mine[0]["turn"] if mine else None, "last": mine[-1]["turn"] if mine else None,
                      "s0": mine[0]["s"] if mine else None, "failed": sum(1 for b in mine if not b["ok"])})

    # the result, on the true kitchen
    result = None
    if end:
        gt = end.get("ground_truth") or {}
        succ = (sec.get("success") or j.get("success") or {})
        world = end.get("world") or []
        names = [r for r in (_name_re(x) for x in succ.get("require") or []) if r]
        food = [w for w in world if any(n.match(w.split(":", 1)[0].strip()) for n in names)]
        missing = set(gt.get("missing") or [])
        checks = [{"rule": _plain(r), "ok": r not in missing} for r in succ.get("require") or []]
        forb = gt.get("forbidden_present") or []
        bad = [_plain(f).replace("burner_any: on", "a burner left on").replace(": ", " ") for f in succ.get("forbid") or []]
        if bad or forb:
            checks.append({"rule": ("none of: " + ", ".join(bad)) if not forb else "found: " + ", ".join(map(str, forb)),
                           "ok": not forb})
        tt = end.get("totals") or {}
        result = {"success": gt.get("success"), "outcome": end.get("outcome"), "summary": end.get("summary"),
                  "food": food, "checks": checks, "turns": tt.get("turns"), "errors": tt.get("errors"),
                  "agent_cost": tt.get("cost_usd"), "sim_s": tt.get("sim_s"), "wall_s": tt.get("wall_s")}

    return {"typed": typed or (meta or {}).get("dish") or (j.get("name") or "").removeprefix("web_").replace("_", " ") or None,
            "goal": live.get("goal") or j.get("goal"), "recipe": recipe, "items": items,
            "kitchen": sorted(here), "env": env, "plan": steps, "beats": beats, "result": result,
            "video_len": max(marks.values()) if marks else None}
