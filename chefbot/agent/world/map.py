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
    def from_dict(cls, raw: dict) -> "WorldMap":
        """A map file. Objects saved by a past run (to_dict(now=...)) carry `source`, `conf`, `misses`: they load
        as a prior map (source "map") at that confidence times belief.PRIOR, the past source kept as a note.
        Maps without those keys (env maps, older memories) load as a plain prior map."""
        from chefbot.agent.world.belief import PRIOR, SOURCES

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
                    belief = {"conf": None if conf is None else float(conf) * PRIOR, "note": note}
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
    def load(cls, path: str | Path) -> "WorldMap":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def to_dict(self, now: float | None = None, closed=lambda name: False) -> dict:
        """The map file. With `now` (run time), objects carry their belief (source, conf at `now`, misses) for
        the next run, and objects believed below belief.DROP are left out. closed(fixture) -> bool: the fixture
        is a closed container (decays slower)."""
        from chefbot.agent.world.belief import DROP, confidence

        out: dict = {"frame": self.frame, "fixtures": {}, "objects": {}}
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
                if e.misses:
                    spec["misses"] = e.misses
                if e.note and e.source == "map":
                    spec["note"] = e.note
            out["fixtures" if e.kind == "fixture" else "objects"][e.name] = spec
        return out

    def save(self, path: str | Path, now: float | None = None, closed=lambda name: False) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(now, closed), sort_keys=False))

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
