"""Semantic map: named fixtures and objects with rough locations.

Env-agnostic: no sim names, no parts, no geometry beyond a location and an
optional facing direction (toward open floor). Object entries also carry the
belief behind them (agent/world/belief.py): where it came from, when it was last
confirmed and how many looks missed it; a saved map keeps them for the next run.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from chefbot.interface.types import Pose2D

_SUFFIX = re.compile(r"_\d+$")


class MemoryMismatch(ValueError):
    """A saved kitchen memory from another kitchen than this run's."""


def _seconds_since(iso: str | None) -> float:
    import datetime as dt

    try:
        then = dt.datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return 0.0
    if then.tzinfo is None:
        then = then.replace(tzinfo=dt.timezone.utc)
    return max(0.0, (dt.datetime.now(dt.timezone.utc) - then).total_seconds())


def _ago(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.0f} h ago"
    return f"{seconds / 86400:.0f} days ago"


def label_of(name: str) -> str:
    """A map entry's label is its name minus any `_n` suffix, with underscores read
    as spaces: counter_2 -> counter, egg_cracker -> egg cracker."""
    return _SUFFIX.sub("", name).replace("_", " ")


def named_in(text: str, entries) -> set[str]:
    """Names of the map entries `text` speaks of: by exact name (egg_2, counter_1), or by label ("eggs", "the
    egg cracker": every entry with that label, unless one of them is named exactly). Longer phrases first, so
    "egg cracker" is not also an egg."""
    words = " " + re.sub(r"[_\-]", " ", text.lower()) + " "
    entries = list(entries)
    phrases = {e.name.lower().replace("_", " ") for e in entries} | {e.label.lower() for e in entries}
    named, exact_labels, labels = set(), set(), set()
    for phrase in sorted(phrases, key=len, reverse=True):
        pattern = rf"\b{re.escape(phrase)}(?:e?s)?\b"
        if not re.search(pattern, words):
            continue
        words = re.sub(pattern, " # ", words)
        for e in entries:
            if e.name.lower().replace("_", " ") == phrase and e.label.lower() != phrase:
                named.add(e.name)  # a numbered name: that one
                exact_labels.add(e.label)
            elif e.label.lower() == phrase:
                labels.add(e.label)
    return named | {e.name for e in entries if e.label in labels and e.label not in exact_labels}


@dataclass(frozen=True)
class MapEntry:
    name: str
    location: tuple[float, float]
    facing: tuple[float, float] | None = None
    kind: str = "fixture"  # "fixture" | "object"
    inside: str | None = None  # objects: name of the fixture holding it
    # The belief behind an object entry (agent/world/belief.py); fixtures ignore these.
    source: str = "map"  # "you" (you put it there), "seen", "map" (a prior map), "told"
    seen_t: float | None = None  # run time it was last confirmed there (None: not this run)
    conf: float | None = None  # confidence at seen_t (None: the source's base)
    misses: int = 0  # detects that should have seen it there and did not
    note: str | None = None  # where a remembered belief came from ("you put it there last run")

    @property
    def label(self) -> str:
        return label_of(self.name)

    def distance_to(self, pose: Pose2D) -> float:
        return math.hypot(self.location[0] - pose.x, self.location[1] - pose.y)


class WorldMap:
    def __init__(self, entries: list[MapEntry], frame: str = "world"):
        self.frame = frame
        self._entries = {e.name: e for e in entries}
        if len(self._entries) != len(entries):
            raise ValueError("duplicate names in map")

    @classmethod
    def from_dict(cls, raw: dict, kitchen: str | None = None, age_s: float | None = None) -> "WorldMap":
        """A map file. Objects saved by a past run (to_dict(now=...)) carry `source`, `conf`, `misses`: they load
        as a prior map (source "map") at that confidence times belief.PRIOR, the past source kept as a note.
        Maps without those keys (env maps, older memories) load as a plain prior map.

        Between sessions (the file's `saved:` header): each saved confidence also fades for the time since it was
        saved, with the same half-lives as during a run (an object in a closed container fades slower), down to
        belief.FLOOR: people use the kitchen between runs. age_s: that time in seconds (None: the wall clock since
        `saved.at`). kitchen: this run's kitchen (lessons.kitchen_key); a memory saved in another kitchen raises
        MemoryMismatch (its positions mean nothing here)."""
        from chefbot.agent.world.belief import FLOOR, HALF_LIFE_CLOSED_S, HALF_LIFE_S, PRIOR, SOURCES

        saved = raw.get("saved") if isinstance(raw.get("saved"), dict) else None
        if saved and kitchen and saved.get("kitchen") and saved["kitchen"] != kitchen:
            raise MemoryMismatch(f"the memory is of kitchen {saved['kitchen']}, this run is in {kitchen}")
        if saved and age_s is None:
            age_s = _seconds_since(saved.get("at"))
        age_s = max(0.0, float(age_s or 0.0)) if saved else 0.0
        ago = _ago(age_s) if saved and age_s >= 90 else None  # a session right after the last: nothing to say
        entries = []
        for kind, section in (("fixture", "fixtures"), ("object", "objects")):
            for name, spec in (raw.get(section) or {}).items():
                facing = spec.get("facing")
                belief: dict = {}
                if kind == "object" and ("conf" in spec or "source" in spec):
                    # The saved conf already counts the misses: they come back as a note, not as misses again.
                    was, conf, missed = spec.get("source"), spec.get("conf"), int(spec.get("misses", 0))
                    note = spec.get("note") or (f"{SOURCES[was]} last run" if was in SOURCES and was != "map" else None)
                    if missed:
                        note = f"{note + '; ' if note else ''}not found there {missed}x last run"
                    if conf is not None:
                        half = HALF_LIFE_CLOSED_S if spec.get("enclosed") else HALF_LIFE_S
                        conf = float(conf) * PRIOR * max(FLOOR, 0.5 ** (age_s / half))
                    if ago:
                        note = f"{note + '; ' if note else ''}saved {ago}"
                    belief = {"conf": conf, "note": note}
                entries.append(
                    MapEntry(
                        name=name,
                        location=(float(spec["location"][0]), float(spec["location"][1])),
                        facing=(float(facing[0]), float(facing[1])) if facing else None,
                        kind=kind,
                        inside=spec.get("in"),
                        **belief,
                    )
                )
        return cls(entries, raw.get("frame", "world"))

    @classmethod
    def load(cls, path: str | Path, kitchen: str | None = None, age_s: float | None = None) -> "WorldMap":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()), kitchen, age_s)

    def to_dict(self, now: float | None = None, closed=lambda name: False, kitchen: str | None = None) -> dict:
        """The map file. With `now` (run time), objects carry their belief (source, conf at `now`, misses) for
        the next run, and objects believed below belief.DROP are left out. closed(fixture) -> bool: the fixture
        is a closed container (decays slower; saved as `enclosed` so the time between sessions decays it the same
        way). With `now`, a `saved:` header records when (wall clock) and in which kitchen."""
        from chefbot.agent.world.belief import DROP, confidence

        out: dict = {"frame": self.frame, "fixtures": {}, "objects": {}}
        if now is not None:
            import datetime as dt

            out = {"saved": {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "kitchen": kitchen,
                             "run_s": round(now, 1)}, **out}  # fmt: skip
        for e in self._entries.values():
            spec: dict = {"location": [round(v, 3) for v in e.location]}
            if e.facing is not None:
                spec["facing"] = [round(v, 3) for v in e.facing]
            if e.inside is not None:
                spec["in"] = e.inside
            if now is not None and e.kind == "object":
                conf = confidence(e, now, closed(e.inside) if e.inside else False)
                if conf < DROP:
                    continue
                spec.update(source=e.source, conf=round(conf, 3))
                if e.inside and closed(e.inside):
                    spec["enclosed"] = True
                if e.misses:
                    spec["misses"] = e.misses
                if e.note and e.source == "map":
                    spec["note"] = e.note
            out["fixtures" if e.kind == "fixture" else "objects"][e.name] = spec
        return out

    def save(self, path: str | Path, now: float | None = None, closed=lambda name: False, kitchen: str | None = None) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(now, closed, kitchen), sort_keys=False))

    def get(self, name: str) -> MapEntry | None:
        return self._entries.get(name)

    def put(self, entry: MapEntry) -> None:
        """Add an entry, or replace the one with its name (an object put down or seen somewhere new)."""
        self._entries[entry.name] = entry

    def remove(self, name: str) -> None:
        """Forget an entry (an object that has been picked up is no longer where the map says)."""
        self._entries.pop(name, None)

    def list(self) -> list[MapEntry]:
        return list(self._entries.values())

    def labels(self) -> set[str]:
        return {e.label for e in self._entries.values()}

    def in_range(self, pose: Pose2D, radius: float) -> list[MapEntry]:
        """Entries within `radius` of `pose`, nearest first."""
        near = [e for e in self._entries.values() if e.distance_to(pose) <= radius]
        return sorted(near, key=lambda e: e.distance_to(pose))
