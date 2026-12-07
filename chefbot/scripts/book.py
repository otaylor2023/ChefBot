"""The recipe book behind the front page (run_live's /): favourites, last played, downloaded, and the pantry.

  favourites   chefbot/book/favorites.yaml: jobs that cook in RoboCasa, picked by hand
  downloaded   chefbot/book/downloaded/<job>.json: one per recipe brought in from the web (cook.py --find-only writes
               it once the recipe is mapped onto the kitchen as chefbot/jobs/web_<dish>.yaml), so it stays in the repo
  last played  the newest run of each job, from the run folders
  pantry       the foods the robot last believed it had, from the newest RoboCasa run's belief log, faded for the
               time since (agent/world/belief.py: halves every 30 min on a counter, 60 min in the fridge)
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
BOOK = REPO / "chefbot" / "book"
JOBS = REPO / "chefbot" / "jobs"

ICONS = [  # first match wins: the job name, then its foods
    ("frittata", "frittata"), ("omelet", "frittata"), ("scrambl", "egg"), ("strapazz", "egg"), ("sbattut", "egg"),
    ("covered", "lid"), ("purgatorio", "tomato"), ("shakshuka", "tomato"), ("pomodor", "tomato"),
    ("hot_dog", "hotdog"), ("hotdog", "hotdog"), ("funghi", "mushroom"), ("mushroom", "mushroom"), ("salsiccia", "sausage"),
    ("sausage", "sausage"), ("patate", "potato"), ("potato", "potato"), ("chicken", "chicken"), ("vegetable", "pepper"),
    ("pepper", "pepper"), ("fruit", "fruit"), ("tomato", "tomato"), ("egg", "egg"), ("pancake", "pancake"),
    ("toast", "bread"), ("bread", "bread"), ("steak", "steak"), ("grill", "steak"), ("stir_fry", "pepper"),
]
FOODS = {"egg", "cracked egg", "bread", "bacon", "pancake", "sausage", "tomato", "onion", "cheese", "butter", "milk", "water",
         "rice", "pasta", "steak", "hot dog", "corn", "potato", "mushroom", "carrot", "broccoli", "fish", "chicken breast",
         "pork chop", "zucchini", "bell pepper", "asparagus", "shrimp", "hotdog bun", "apple", "banana", "orange", "kiwi",
         "strawberry", "grapes", "lemon", "lime"}


def _yaml(p: Path) -> dict:
    try:
        return yaml.safe_load(p.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def icon_for(name: str, job: dict | None = None) -> str:
    text = name.lower()
    for key, icon in ICONS:
        if key in text:
            return icon
    for o in ((job or {}).get("robocasa") or (job or {}).get("symbolic") or {}).get("objects") or []:
        kind = str(o.get("category") or o.get("kind") or o.get("name") or "")
        for key, icon in ICONS:
            if key in kind:
                return icon
    return "plate"


def _title(job_name: str, job: dict) -> str:
    m = re.search(r"\n\n(.+?)\n\nIngredients", job.get("prompt") or "")
    if m:
        return re.sub(r"\s*\(.*\)$", "", m.group(1)).strip()
    return job_name.removeprefix("web_").replace("_", " ").capitalize()


def recipe(job_name: str) -> dict | None:
    """What the recipe sheet shows: title, source, ingredients and steps, how the kitchen stands in for it."""
    p = JOBS / f"{job_name}.yaml"
    if not re.fullmatch(r"[a-z0-9_]+", job_name) or not p.exists():
        return None
    j = _yaml(p)
    prompt = j.get("prompt") or ""
    ingredients, steps = [], []
    m = re.search(r"Ingredients\n(.*?)(?:\n\n|$)", prompt, re.S)
    if m:
        ingredients = [x.strip("- ").strip() for x in m.group(1).splitlines() if x.strip()]
    m = re.search(r"(?:Instructions|Steps)\n(.*?)(?:\n\n[A-Z][a-z]+:|\Z)", prompt, re.S)
    if m:
        steps = [re.sub(r"^\d+[.)]\s*", "", x).strip() for x in m.group(1).splitlines() if re.match(r"\s*\d+[.)]", x)]
    if not steps:
        steps = [s.get("goal") for s in j.get("steps") or [] if s.get("goal")]
    src = j.get("source") or {}
    rc = j.get("robocasa") or {}
    fav = {f["job"]: f for f in favorites_raw()}
    dl = entry_for(p) or {}
    return {"job": job_name, "title": (fav.get(job_name) or {}).get("title") or dl.get("title") or _title(job_name, j),
            "icon": (fav.get(job_name) or {}).get("icon") or dl.get("icon") or icon_for(job_name, j),
            "goal": j.get("goal"), "url": src.get("url") or dl.get("url"), "ingredients": ingredients, "steps": steps,
            "swapped": src.get("swapped") or [], "left_out": src.get("left_out") or [],
            "kitchen": sorted({str(o.get("category") or o.get("name")).replace("_", " ") for o in rc.get("objects") or []}),
            "robocasa": bool(rc), "favorite": job_name in fav, "downloaded": bool(dl)}


def favorites_raw() -> list[dict]:
    return [f for f in _yaml(BOOK / "favorites.yaml").get("favorites") or [] if (JOBS / f"{f['job']}.yaml").exists()]


def entry_for(job: Path) -> dict | None:
    return _json(BOOK / "downloaded" / f"{Path(job).stem}.json")


def add_downloaded(dish: str, job: Path, find_run: Path | None, lib: str) -> dict:
    """Record a recipe brought in from the web (cook.py --find-only), so the front lists it under Downloaded."""
    j = _yaml(job)
    meta = _json(find_run / "recipe.meta.json", {}) if find_run else {}
    entry = {"job": job.stem, "dish": dish, "title": (meta or {}).get("title") or _title(job.stem, j),
             "url": (meta or {}).get("url") or (j.get("source") or {}).get("url"), "icon": icon_for(job.stem + " " + dish, j),
             "robocasa": bool(j.get("robocasa")), "library": lib, "at": time.strftime("%Y-%m-%d %H:%M"),
             "find_run": str(find_run) if find_run else None}
    (BOOK / "downloaded").mkdir(parents=True, exist_ok=True)
    (BOOK / "downloaded" / f"{job.stem}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n")
    return entry


def _card(job_name: str, title: str | None = None, icon: str | None = None, **extra) -> dict:
    j = _yaml(JOBS / f"{job_name}.yaml")
    return {"job": job_name, "title": title or _title(job_name, j), "icon": icon or icon_for(job_name, j),
            "robocasa": bool(j.get("robocasa")), **extra}


def shelves(runs: list[dict]) -> dict:
    """The front page's three rows. runs: run_live's Server.runs() (newest first)."""
    favs = [_card(f["job"], f.get("title"), f.get("icon")) for f in favorites_raw()]
    down, seen = [], set()
    for p in sorted((BOOK / "downloaded").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        e = _json(p, {})
        if e and (JOBS / f"{e['job']}.yaml").exists():
            down.append(_card(e["job"], e.get("title"), e.get("icon"), at=e.get("at"), url=e.get("url")))
            seen.add(e["job"])
    for p in sorted(JOBS.glob("web_*.yaml"), key=lambda p: p.stat().st_mtime, reverse=True):
        if p.stem not in seen and "robocasa:" in p.read_text():  # downloaded before the book kept entries
            down.append(_card(p.stem, at=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                              url=(_yaml(p).get("source") or {}).get("url")))
    last, done = [], set()
    for r in runs:
        task = r.get("task")
        if not task or task in done or r.get("env") != "robocasa" or not r.get("done") or not (JOBS / f"{task}.yaml").exists():
            continue
        done.add(task)
        fav = next((f for f in favs if f["job"] == task), None)
        last.append(_card(task, fav and fav["title"], fav and fav["icon"], run=r["name"], path=r["path"],
                          success=r.get("success"), when=time.strftime("%b %d, %H:%M", time.localtime(r["mtime"]))))
        if len(last) == 8:
            break
    return {"favorites": favs, "last": last, "downloaded": down}


def recipe_foods() -> set[str]:
    """The foods the favourite and downloaded recipes put in the RoboCasa kitchen."""
    names = [f["job"] for f in favorites_raw()] + [p.stem for p in (BOOK / "downloaded").glob("*.json")]
    out = set()
    for n in names:
        for o in (_yaml(JOBS / f"{n}.yaml").get("robocasa") or {}).get("objects") or []:
            kind = str(o.get("category") or o.get("name") or "").replace("_", " ")
            if kind in FOODS:
                out.add(kind)
    return out


def _last_belief(run: Path) -> dict | None:
    log = run / "run.jsonl"
    if not log.exists():
        return None
    last = None
    for line in log.read_text().splitlines():
        if '"kind": "belief"' in line:
            last = line
    return json.loads(last) if last else None


def pantry(runs: list[dict], limit: int = 40) -> dict:
    """Foods the robot believed it had, each from the newest RoboCasa run that saw it: where, when it was last
    confirmed (wall time), and the confidence now, faded for the time since (as agent/world/belief.py fades it)."""
    best: dict[str, dict] = {}
    newest = None
    for r in [x for x in runs if x.get("env") == "robocasa" and x.get("done")][:limit]:
        run = Path(r["path"])
        b = _last_belief(run)
        if not b:  # an older run kept no belief log: what it was told at the start, its job's objects
            j = _yaml(run / "job.yaml") if (run / "job.yaml").exists() else _yaml(JOBS / f"{r.get('task')}.yaml")
            objs0 = (j.get("robocasa") or {}).get("objects") or []
            if not objs0:
                continue
            b = {"t": 0, "where": {str(o.get("name") or o.get("category")): {"value": o.get("on") or o.get("in") or o.get("surface") or o.get("near"),
                                                                             "source": "map", "t": 0} for o in objs0}}
            end_wall = r["mtime"]
        else:
            end_wall = (run / "end.json").stat().st_mtime if (run / "end.json").exists() else r["mtime"]
        newest = newest or {"run": r["name"], "task": r.get("task"), "at": time.strftime("%b %d, %H:%M", time.localtime(end_wall))}
        sim_end = float(b.get("t") or 0)
        objs = (b.get("map") or {}).get("objects") or {}
        where = b.get("where") or {}
        for name in set(objs) | set(where):
            kind = re.sub(r"_\d+$", "", name).replace("_", " ")
            if kind not in FOODS or kind in best:
                continue
            o = objs.get(name) or {}
            w = where.get(name) or {}
            seen_sim = o.get("last_seen") if o.get("last_seen") is not None else w.get("t")
            seen_wall = end_wall - max(0.0, sim_end - float(seen_sim or 0))
            age = max(0.0, time.time() - seen_wall)
            half = 3600.0 if o.get("enclosed") else 1800.0
            base = o.get("confidence") if o.get("confidence") is not None else (0.8 if w.get("source") == "map" else 0.95)
            conf = float(base) * max(0.3, 0.5 ** (age / half))
            place = o.get("in") or w.get("value")
            used = place in ("plate", "pan", "pot", "bowl", "saucepan") and w.get("source") == "you"
            best[kind] = {"name": kind, "where": str(place or "").replace("_", " "), "conf": round(conf, 3),
                          "source": o.get("source") or w.get("source"), "age_s": round(age), "used": used,
                          "run": r["name"], "dish": r.get("task")}
    for kind in sorted(recipe_foods() - set(best)):  # what the book's recipes need, never seen by the robot
        best[kind] = {"name": kind, "where": "", "conf": 0.0, "source": None, "age_s": None, "used": False, "run": None,
                      "dish": None, "never": True}
    foods = sorted(best.values(), key=lambda f: (f.get("never", False), f["used"], -f["conf"]))
    return {**(newest or {"run": None}), "foods": foods}


def thumb(run: Path) -> Path | None:
    """A still from near the end of the run's video (the dish served): the overview panel only (the video is
    overview | shoulder camera | map over a caption bar, 640 px panels), cached in runs/thumbs/."""
    video = run / "video.mp4"
    out = REPO / "runs" / "thumbs" / f"{run.name}.jpg"
    if out.exists() or not video.exists():
        return out if out.exists() else None
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-sseof", "-2", "-i", str(video), "-frames:v", "1",
                    "-vf", "crop=640:448:0:32,scale=640:-2", "-q:v", "3", str(out)], capture_output=True)
    return out if out.exists() else None
