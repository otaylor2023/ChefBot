"""The kitchen as a top-down 2D map, turn by turn: what the agent believes against what is true.

Used by run_viewer.py (the synced trace / map / video page) and to_harbor.py (a map image per turn).

  layout_for(run, start)        fixtures with their floor positions (and the occupancy grid, for RoboCasa)
  beliefs(run, turns)           the agent's belief after each turn: belief.jsonl if the run logged it (run_agent.py
                                does since Dec 2026), else the KITCHEN block of the TASK STATE it was sent next turn
  truth_from_world(lines)       where everything truly is, from the kitchen lines of the run log
  compare(belief, truth)        per object: ok, misplaced, unknown (true, not believed), missing (believed, not there)
  placed(layout, belief, truth, diff, pose)   floor positions for both, for drawing
  render_png(...)               the same map as a PNG (Pillow), for Harbor's trajectory

Belief fields other threads add (a map entry's confidence, last_seen, a fact's source) are carried through as they are.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PLACE_RE = re.compile(r"^(?P<obj>[^:]+): (?:on|inside|in) (?P<where>.+)$")
STATE_RE = re.compile(r"^(?P<name>[^:\s]+): (?P<state>on|off|open|closed)$")


def _load(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


# -- the layout: fixtures and the floor ------------------------------------------------------------------------------

def _grid(map_dir: Path) -> dict | None:
    """The occupancy grid as a transparent PNG (occupied cells grey), north up, with its world bounds."""
    try:
        import numpy as np
        from PIL import Image

        occ = np.load(map_dir / "grid.npy")
        meta = yaml.safe_load((map_dir / "grid.yaml").read_text())
    except Exception:  # no grid, or no numpy / Pillow: the map is drawn without the floor
        return None
    res, (ox, oy) = float(meta["resolution"]), meta["origin"][:2]
    h, w = occ.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[occ] = (150, 158, 150, 150)
    img = Image.fromarray(rgba[::-1], "RGBA")
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    free = np.argwhere(~occ)
    if len(free):
        (r0, c0), (r1, c1) = free.min(0), free.max(0)
        bounds = [ox + c0 * res, oy + r0 * res, ox + (c1 + 1) * res, oy + (r1 + 1) * res]
    else:
        bounds = [ox, oy, ox + w * res, oy + h * res]
    return {"png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "x0": ox, "y0": oy,
            "x1": ox + w * res, "y1": oy + h * res, "free": [round(v, 3) for v in bounds]}


def _fixtures(raw: dict, widths: dict | None = None) -> dict:
    out = {}
    for name, spec in (raw or {}).items():
        loc = spec.get("location") or [0, 0]
        out[name] = {"xy": [float(loc[0]), float(loc[1])], "facing": [float(v) for v in (spec.get("facing") or [0, 1])],
                     "width": float((widths or {}).get(name, spec.get("width", 0.25 if name.startswith("burner") else 0.6)))}
    return out


def _robocasa_dirs(run: Path, start: dict) -> list[Path]:
    task, lay, sty = start.get("task"), start.get("layout"), start.get("style")
    out = [Path(start["map_dir"])] if start.get("map_dir") else []
    if lay is None:
        return out
    name = f"{task}_layout{int(lay):03d}_style{int(sty or lay):03d}"
    for base in (run.parent, run.parent.parent, run.parent.parent.parent, REPO / "runs"):
        out.append(base / "maps" / name)
    out.append(REPO / "maps" / f"robocasa_layout{int(lay):03d}_style{int(sty or lay):03d}")
    return out


def _job(start: dict) -> dict:
    f = start.get("task_file")
    if not f:
        return {}
    p = Path(f) if Path(f).is_absolute() else REPO / f
    try:
        return yaml.safe_load(p.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def layout_for(run: Path, start: dict, first_belief: dict | None = None) -> dict:
    """{"fixtures": {name: {xy, facing, width}}, "grid": {...} | None, "source": str, "objects": {name: in}}.
    Never empty: with nothing found the fixtures are spread on a line, so the map still shows what is where."""
    env = start.get("env")
    if env == "robocasa" or start.get("map_dir"):
        for d in _robocasa_dirs(run, start):
            if (d / "semantic_map.yaml").exists():
                raw = yaml.safe_load((d / "semantic_map.yaml").read_text()) or {}
                return {"fixtures": _fixtures(raw.get("fixtures")), "grid": _grid(d), "source": str(d),
                        "objects": {k: (v or {}).get("in") for k, v in (raw.get("objects") or {}).items()}}
    if env == "symbolic":
        section = _job(start).get("symbolic") or {}
        try:
            from chefbot.environments.symbolic.world import KITCHENS, World

            kitchen = section.get("kitchen", "default")
            world = World.load(kitchen, section.get("objects") or [])
            path = Path(kitchen) if Path(kitchen).suffix else KITCHENS / f"{kitchen}.yaml"
            widths = {k: v.get("width", 0.6) for k, v in (yaml.safe_load(path.read_text())["fixtures"]).items()}
            m = world.map_dict()
            return {"fixtures": _fixtures(m["fixtures"], widths), "grid": None, "source": f"symbolic kitchen {kitchen}",
                    "objects": {k: v.get("in") for k, v in m["objects"].items()}}
        except Exception:
            pass
    if first_belief and (first_belief.get("map") or {}).get("fixtures"):
        m = first_belief["map"]
        return {"fixtures": _fixtures(m["fixtures"]), "grid": None, "source": "belief.jsonl",
                "objects": {k: (v or {}).get("in") for k, v in (m.get("objects") or {}).items()}}
    names = sorted({w.split(":")[0] for w in start.get("world") or [] if STATE_RE.match(w)})
    return {"fixtures": {n: {"xy": [i * 0.9, 0.0], "facing": [0, 1], "width": 0.6} for i, n in enumerate(names)},
            "grid": None, "source": "none (fixtures spread on a line)", "objects": {}}


# -- the truth ------------------------------------------------------------------------------------------------------

def truth_from_world(world: list[str]) -> dict:
    """{"held": obj | None, "where": {obj: holder ("held" if in the gripper)}, "states": {fixture: state}}."""
    held, where, states = None, {}, {}
    for line in world or []:
        line = re.sub(r"\s*\([^)]*\)$", "", line.strip())
        if line.startswith("held: "):
            v = line[6:].strip()
            held = None if v in ("nothing", "") else v
            continue
        m = PLACE_RE.match(line)
        if m and " = " not in line:
            where[m["obj"].strip()] = m["where"].strip()
            continue
        if line.endswith(": held"):
            where[line[:-6].strip()] = "held"
            continue
        s = STATE_RE.match(line)
        if s:
            states[s["name"]] = s["state"]
    if held:
        where[held] = "held"
    return {"held": held, "where": where, "states": states}


# -- the belief -----------------------------------------------------------------------------------------------------

def _split_top(text: str, sep: str = ",") -> list[str]:
    """Split on sep outside brackets."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [p.strip() for p in out if p.strip()]


def _name_note(item: str) -> tuple[str, str | None]:
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", item)
    return (m.group(1).strip(), m.group(2).strip()) if m else (item.strip(), None)


def _contents(text: str, holder: str, where: dict, notes: dict) -> None:
    """'pan (you put it here) · inside: tomato (..), egg (..)' on `holder`."""
    parts = text.split(" · inside: ")
    on = holder
    for i, part in enumerate(parts):
        names = []
        for item in _split_top(part):
            name, note = _name_note(item)
            if not name:
                continue
            where[name] = on
            if note:
                notes[name] = note
            names.append(name)
        if names:
            on = names[-1]


def parse_kitchen_block(state: str) -> dict | None:
    """The KITCHEN block of a TASK STATE (agent/world/kitchen.py renders it) as
    {"held", "where": {obj: holder}, "notes": {name: why the agent thinks so}, "fixtures": {name: note}}."""
    if not state:
        return None
    m = re.search(r"(?m)^KITCHEN\b[^\n]*\n((?:[ \t]+\S[^\n]*\n?)*)", state)
    if not m:
        return None
    held, where, notes, fixtures = None, {}, {}, {}
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("holding:"):
            rest = line[len("holding:"):].strip()
            first, _, inside = rest.partition(" · inside: ")
            name, note = _name_note(first)
            if name and name != "nothing":
                held = name
                where[name] = "held"
                if inside:
                    _contents(inside, name, where, notes)
            continue
        head, rest = (re.split(r"\s{2,}", line, maxsplit=1) + [""])[:2]
        heads = _split_top(head)
        group_note = rest[1:-1] if rest.startswith("(") and rest.endswith(")") else None
        for h in heads:
            name, note = _name_note(h)
            fixtures[name] = note or group_note
        if rest and not rest.startswith("(") and len(heads) == 1:
            _contents(rest, _name_note(heads[0])[0], where, notes)
    return {"held": held, "where": where, "notes": notes, "fixtures": fixtures, "source": "TASK STATE"}


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def belief_from_log(entry: dict) -> dict:
    """A belief.jsonl line ({"turn", "map", "where", "states", "held", "missing"}) in parse_kitchen_block's shape.
    Facts' and map entries' other fields (confidence, last_seen, source, t) are kept under "meta"."""
    where, notes, meta = {}, {}, {}
    objects = ((entry.get("map") or {}).get("objects") or {})
    for name, spec in objects.items():
        spec = spec or {}
        if spec.get("in"):
            where[name] = spec["in"]
        meta[name] = {k: v for k, v in spec.items() if k not in ("in",)}
    for name, fact in (entry.get("where") or {}).items():
        fact = fact if isinstance(fact, dict) else {"value": fact}
        if fact.get("value"):
            where[name] = fact["value"]
        meta.setdefault(name, {}).update({k: v for k, v in fact.items() if k != "value"})
        if fact.get("source"):
            notes[name] = f"{fact['source']}" + (f" at {fact['t']:.0f}s" if isinstance(fact.get("t"), (int, float)) else "")
    held = entry.get("held")
    held = held.get("id") if isinstance(held, dict) else held
    if held:
        where[held] = "held"
    for gone in entry.get("missing") or []:
        meta.setdefault(gone, {})["agent_thinks_gone"] = True
    fixtures = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in (entry.get("states") or {}).items()}
    return {"held": held, "where": where, "notes": notes, "fixtures": fixtures, "meta": _plain(meta), "source": "belief.jsonl"}


def load_belief_log(run: Path) -> dict[int, dict]:
    """{turn: belief.jsonl entry}; also run.jsonl lines of kind 'belief' (another logger may put it there)."""
    out = {}
    for f in (run / "belief.jsonl", run / "run.jsonl"):
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if f.name == "run.jsonl" and e.get("kind") != "belief":
                continue
            if isinstance(e, dict) and e.get("turn") is not None:
                out[int(e["turn"])] = e
    return out


def beliefs(run: Path, turns: list[dict], start_objects: dict | None = None) -> dict[int, dict]:
    """The agent's belief after each turn. From belief.jsonl when logged; else the KITCHEN block of the next turn's
    TASK STATE (what the agent was told right after this turn); the last turn keeps the one before it. Turn 0 (before
    the first action) is the start map."""
    log = load_belief_log(run)
    out: dict[int, dict] = {}
    ns = [t["turn"] for t in turns]
    states = {t["turn"]: ((t.get("request") or {}).get("state") or "") for t in turns}
    prev = None
    if start_objects:
        prev = {"held": None, "where": {k: v for k, v in start_objects.items() if v}, "notes": {}, "fixtures": {},
                "source": "start map"}
    for i, n in enumerate(ns):
        b = None
        if n in log:
            b = belief_from_log(log[n])
        else:
            for m in ns[i + 1:]:
                if states.get(m):
                    b = parse_kitchen_block(states[m])
                    if b:
                        b["source"] = f"TASK STATE of t{m}"
                    break
            if b is None and n == 0 and states.get(ns[1] if len(ns) > 1 else n):
                b = parse_kitchen_block(states[ns[1]])
        if b is None and prev is not None:
            b = dict(prev, source=(prev.get("source") or "") + " (carried)" if "(carried)" not in (prev.get("source") or "") else prev.get("source"))
        out[n] = b
        prev = b or prev
    return out


# -- comparing them --------------------------------------------------------------------------------------------------

def _anchor(name: str, where: dict, fixtures: dict, depth: int = 0) -> str:
    """The fixture (or 'held') an object ends up on, following what it is in or on."""
    if name == "held" or name in fixtures or depth > 8:
        return name
    w = where.get(name)
    if w is None:
        return name
    return _anchor(w, where, fixtures, depth + 1)


def _same(a: str | None, b: str | None, fixtures: dict) -> bool:
    if a == b:
        return True
    if not a or not b:
        return False
    stove = {k for k in fixtures if k.startswith("burner")} | {"stove"}
    return a in stove and b in stove and ("stove" in (a, b))


def compare(belief: dict | None, truth: dict, fixtures: dict) -> list[dict]:
    """One row per object either side knows: status ok / misplaced / unknown / missing."""
    bw = (belief or {}).get("where") or {}
    tw = truth.get("where") or {}
    rows = []
    for obj in sorted(set(bw) | set(tw)):
        if obj in fixtures:
            continue
        b, t = bw.get(obj), tw.get(obj)
        ba, ta = (_anchor(obj, bw, fixtures) if b else None), (_anchor(obj, tw, fixtures) if t else None)
        if b and t:
            # one side may know only the fixture (a map entry's "in"): then the same fixture is agreement
            coarse = b in fixtures or t in fixtures or b == "held" or t == "held"
            status = "ok" if _same(b, t, fixtures) or (coarse and _same(ba, ta, fixtures)) else "misplaced"
        elif t:
            status = "unknown"
        else:
            status = "missing"
        meta = ((belief or {}).get("meta") or {}).get(obj) or {}
        rows.append({"obj": obj, "status": status, "belief": b, "truth": t, "belief_at": ba, "truth_at": ta,
                     "note": ((belief or {}).get("notes") or {}).get(obj), "meta": meta or None})
    return rows


# -- positions -------------------------------------------------------------------------------------------------------

def placed(layout: dict, diff: list[dict], pose: dict | None) -> dict:
    """Floor positions for each object, believed and true, in slots in front of its fixture (the same slot for the
    same object on both sides, so agreeing marks overlap). Objects on an unknown fixture go to a tray (None)."""
    fx = layout["fixtures"]
    by_anchor: dict[str, list[str]] = {}
    for r in diff:
        for a in {r["belief_at"], r["truth_at"]} - {None}:
            by_anchor.setdefault(a, [])
            if r["obj"] not in by_anchor[a]:
                by_anchor[a].append(r["obj"])

    def xy(obj: str, anchor: str | None):
        if anchor is None:
            return None
        if anchor == "held":
            if not pose:
                return None
            a = math.radians(pose.get("yaw_deg") or 0)
            return [pose["x"] + 0.28 * math.cos(a), pose["y"] + 0.28 * math.sin(a)]
        f = fx.get(anchor)
        if f is None and "floor" in anchor and pose:  # dropped: drawn at the robot's feet
            k = sorted(by_anchor.get(anchor) or [obj]).index(obj)
            return [round(pose["x"] - 0.35 + 0.15 * k, 3), round(pose["y"] - 0.35, 3)]
        if f is None:
            return None
        objs = sorted(by_anchor.get(anchor) or [obj])
        k, n = objs.index(obj) if obj in objs else 0, len(objs)
        fdx, fdy = f["facing"]
        ax, ay = -fdy, fdx
        step = 0.15 if anchor.startswith("burner") else min(0.2, max(0.13, f["width"] / max(n, 1)))
        off = (k - (n - 1) / 2) * step
        out = 0.06 if anchor.startswith("burner") else 0.18
        return [round(f["xy"][0] + ax * off + fdx * out, 3), round(f["xy"][1] + ay * off + fdy * out, 3)]

    return {r["obj"]: {"b": xy(r["obj"], r["belief_at"]), "t": xy(r["obj"], r["truth_at"])} for r in diff}


def bounds(layout: dict, poses: list[dict], paths: list[list]) -> list[float]:
    pts = [f["xy"] for f in layout["fixtures"].values()] + [[p["x"], p["y"]] for p in poses if p]
    pts += [q for p in paths for q in p]
    if layout.get("grid"):
        g = layout["grid"]["free"]
        pts += [[g[0], g[1]], [g[2], g[3]]]
    xs, ys = [p[0] for p in pts] or [0, 1], [p[1] for p in pts] or [0, 1]
    m = 0.45
    return [min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m]


# -- a PNG of one turn (for Harbor) ----------------------------------------------------------------------------------

COLORS = {"ok": (44, 122, 71), "misplaced": (179, 54, 45), "unknown": (196, 132, 0), "missing": (120, 60, 200)}


def render_png(layout: dict, box: list[float], turn: dict, path: Path, width: int = 640) -> Path | None:
    """The map at one turn: floor, fixtures (burners on: orange, doors open: dashed), true objects (dots), believed
    objects (rings; a line from belief to truth when they differ), the robot and its heading."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    x0, y0, x1, y1 = box
    sc = width / max(x1 - x0, 1e-6)
    h = int((y1 - y0) * sc) + 1
    P = lambda x, y: ((x - x0) * sc, (y1 - y) * sc)  # noqa: E731
    img = Image.new("RGBA", (width, h + 22), (250, 251, 249, 255))
    if layout.get("grid"):
        g = layout["grid"]
        raw = base64.b64decode(g["png"].split(",", 1)[1])
        floor = Image.open(io.BytesIO(raw)).convert("RGBA")
        (ax, ay), (bx, by) = P(g["x0"], g["y1"]), P(g["x1"], g["y0"])
        floor = floor.resize((max(1, int(bx - ax)), max(1, int(by - ay))), Image.NEAREST)
        img.alpha_composite(floor, (int(ax), int(ay)))
    d = ImageDraw.Draw(img)
    states = (turn.get("truth") or {}).get("states") or {}
    for name, f in layout["fixtures"].items():
        cx, cy = P(*f["xy"])
        if name.startswith("burner"):
            r = 0.09 * sc
            on = states.get(name) == "on"
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(240, 140, 40) if on else (225, 228, 224), outline=(110, 116, 110))
            continue
        hw = f["width"] / 2 * sc
        fdx, fdy = f["facing"]
        ax_, ay_ = -fdy, fdx
        dep = 0.5 * sc
        c = [(cx + ax_ * hw, cy - ay_ * hw), (cx - ax_ * hw, cy + ay_ * hw),
             (cx - ax_ * hw - fdx * dep, cy + ay_ * hw + fdy * dep), (cx + ax_ * hw - fdx * dep, cy - ay_ * hw + fdy * dep)]
        d.polygon(c, fill=(236, 239, 235), outline=(60, 160, 90) if states.get(name) == "open" else (110, 116, 110))
        d.text((cx - 3 * len(name), cy - 6), name, fill=(70, 76, 70))
    pos = turn.get("placed") or {}
    for r in turn.get("diff") or []:
        p = pos.get(r["obj"]) or {}
        col = COLORS.get(r["status"], (90, 90, 90))
        if p.get("b") and p.get("t") and p["b"] != p["t"]:
            d.line([P(*p["b"]), P(*p["t"])], fill=col, width=2)
        if p.get("t"):
            x, y = P(*p["t"])
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=col)
            d.text((x + 6, y - 6), r["obj"], fill=(30, 30, 30))
        if p.get("b"):
            x, y = P(*p["b"])
            d.ellipse([x - 8, y - 8, x + 8, y + 8], outline=col, width=2)
            if not p.get("t"):
                d.text((x + 9, y - 6), r["obj"] + " ?", fill=col)
    pose = turn.get("pose")
    if pose:
        x, y = P(pose["x"], pose["y"])
        a = math.radians(pose.get("yaw_deg") or 0)
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(37, 99, 168))
        d.line([x, y, x + 20 * math.cos(a), y - 20 * math.sin(a)], fill=(37, 99, 168), width=3)
    counts = {}
    for r in turn.get("diff") or []:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    d.text((6, h + 4), "dot: true place   ring: agent's belief   " + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())),
           fill=(60, 60, 60))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, quality=85)
    return path
