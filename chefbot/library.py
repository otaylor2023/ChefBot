"""The library a run uses: one coherent choice of recipe verbs (and the states they set), robot skills per kitchen, and
the kitchens' kinds and states (chefbot/libraries/<name>/library.yaml).

    python -m chefbot.library check [name]     # coherence report: problems, and the recipe states each kitchen lacks
    python -m chefbot.library list

Chosen once per process, before any kitchen module reads it: `--library <name>` on the command line, else the
CHEFBOT_LIBRARY environment variable, else "jack" (what ran before libraries existed). The choice is written back to
CHEFBOT_LIBRARY so subprocesses (recipe_planning's find_recipe, run_recipe) use the same one.

Coherence: every kind a group or `accepts` names exists; every verb a skills profile rates is a recipe verb; every
verb rated supported or partial in a kitchen has each state it sets represented by that kitchen; every RoboCasa food
with a 3D model can cook. A library with `strict: true` refuses to load with any of these; otherwise they are
reported (`check`). States no kitchen represents and foods without their own cook stages are listed as gaps.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent / "libraries"
DEFAULT = "jack"
ENV = "CHEFBOT_LIBRARY"


class LibraryError(ValueError):
    pass


def _from_argv(argv: list[str]) -> str | None:
    for i, a in enumerate(argv):
        if a == "--library" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--library="):
            return a.split("=", 1)[1]
    return None


def selected() -> str:
    """The library this process uses (see the module docstring)."""
    return _from_argv(sys.argv[1:]) or os.environ.get(ENV) or DEFAULT


def add_argument(ap) -> None:
    """--library on a script's parser. The choice itself is read from sys.argv when a kitchen module is imported,
    before parsing, so this only documents it and lets argparse accept it."""
    names = available()
    os.environ[ENV] = selected()   # subprocesses (find_recipe, run_recipe, run_agent) use the same library
    ap.add_argument("--library", default=selected(), choices=names,
                    help=f"verbs + skills + kitchens to use ({', '.join(names)}; default {DEFAULT}, or ${ENV})")


def available() -> list[str]:
    return sorted(p.parent.name for p in ROOT.glob("*/library.yaml"))


# ----------------------------------------------------------------------------------------------- the library itself
@dataclass
class Kitchen:
    """One kitchen's kinds, what holds what, spoiled stages, the recipe states it shows, and (RoboCasa) 3D models."""

    name: str
    raw: dict

    def _expand(self, items, seen=()) -> set[str]:
        out: set[str] = set()
        for it in items or []:
            it = str(it)
            if it.startswith("$"):
                key = it[1:]
                if key in seen:
                    raise LibraryError(f"{self.name}: ${key} refers to itself")
                out |= self._resolve(key, seen + (key,))
            else:
                out.add(it)
        return out

    def _resolve(self, key: str, seen=()) -> set[str]:
        for section in ("kinds", "jobs"):
            v = (self.raw.get(section) or {}).get(key)
            if v is not None:
                return {v} if isinstance(v, str) else self._expand(v, seen)
        raise LibraryError(f"{self.name}: no group ${key}")

    def group(self, key: str) -> set[str]:
        """A kinds (or jobs) group as a set, with $references expanded."""
        return set(self._resolve(key))

    def one(self, key: str) -> str:
        v = (self.raw.get("kinds") or {}).get(key)
        if not isinstance(v, str):
            raise LibraryError(f"{self.name}: kinds.{key} should name one kind")
        return v

    def has(self, key: str) -> bool:
        return key in (self.raw.get("kinds") or {}) or key in (self.raw.get("jobs") or {})

    def accepts(self) -> dict[str, set[str] | None]:
        out = {}
        for place, what in (self.raw.get("accepts") or {}).items():
            place = self.one(place[1:]) if place.startswith("$") else place
            out[place] = None if what == "any" else self._expand(what)
        return out

    @property
    def spoiled(self) -> list[str]:
        return list(self.raw.get("spoiled") or [])

    @property
    def represents(self) -> dict[str, dict]:
        return dict(self.raw.get("represents") or {})

    @property
    def models(self) -> dict[str, str]:
        return dict(self.raw.get("models") or {})

    def all_kinds(self) -> set[str]:
        out: set[str] = set()
        for key in self.raw.get("kinds") or {}:
            out |= self.group(key)
        return out


@dataclass
class Problem:
    level: str      # "error" (refused when strict) or "gap" (reported only)
    where: str
    text: str

    def __str__(self):
        return f"[{self.level}] {self.where}: {self.text}"


@dataclass
class Library:
    name: str
    path: Path
    raw: dict
    kitchens: dict[str, Kitchen] = field(default_factory=dict)

    @property
    def strict(self) -> bool:
        return bool(self.raw.get("strict"))

    def file(self, rel: str) -> Path:
        return (self.path.parent / rel).resolve()

    @property
    def verbs_path(self) -> Path:
        return self.file(self.raw["recipe"]["verbs"])

    @property
    def verbs(self) -> dict:
        return yaml.safe_load(self.verbs_path.read_text())

    def skills_path(self, kitchen: str) -> Path:
        return self.file(self.raw["skills"][kitchen])

    def skills(self, kitchen: str) -> dict:
        return yaml.safe_load(self.skills_path(kitchen).read_text())

    @property
    def tools(self) -> tuple[str, ...]:
        """Agent tools and skills only this library offers (library.yaml `tools:`): another library's run is not
        offered them, so its agent sees the tools it always saw."""
        return tuple(self.raw.get("tools") or ())

    @property
    def timing_path(self) -> Path:
        return self.file(self.raw["timing"])

    def kitchen(self, name: str) -> Kitchen:
        return self.kitchens[name]

    # ------------------------------------------------------------------------------------------------ coherence
    def check(self) -> list[Problem]:
        probs: list[Problem] = []
        verbs = (self.verbs.get("verbs") or {})
        timing = yaml.safe_load(self.timing_path.read_text())
        stages = timing.get("cooking") or {}
        for kname, k in self.kitchens.items():
            try:
                kinds = k.all_kinds()
                k.accepts()
            except LibraryError as e:
                probs.append(Problem("error", kname, str(e)))
                continue
            for s in k.spoiled:
                if not any(s in st for st in stages.values()):
                    probs.append(Problem("error", kname, f"spoiled stage {s!r} is no food's cook stage in timing"))
            # skills: verbs exist; a verb the robot can do must leave a state this kitchen can show
            if kname in (self.raw.get("skills") or {}):
                prof = (self.skills(kname).get("verbs") or {})
                for key, rule in prof.items():
                    verb = key.split("/", 1)[0]
                    if verb != "other" and verb not in verbs:
                        probs.append(Problem("error", f"skills.{kname}", f"{key}: no such recipe verb"))
                        continue
                    if (rule or {}).get("status") in ("supported", "partial", "abstract"):
                        for state in _sets(verbs.get(verb) or {}):
                            if not _shown(state, k):
                                probs.append(Problem("error", f"skills.{kname}",
                                                     f"{key} is {rule['status']} but this kitchen can't show {state!r}"))
                for verb in verbs:
                    if verb not in prof:
                        probs.append(Problem("gap", f"skills.{kname}", f"{verb}: not rated (counts as unsupported)"))
            # represents: only properties some verb sets
            known = {s for r in verbs.values() for s in _sets(r)} | {s.split("=")[0] for r in verbs.values() for s in _sets(r)}
            for state, rule in k.represents.items():
                if state not in known:
                    probs.append(Problem("error", kname, f"represents {state!r}, which no recipe verb sets"))
                for kind in (rule or {}).get("kinds") or []:
                    if kind not in kinds:
                        probs.append(Problem("error", kname, f"represents {state!r} for {kind!r}, not a kind here"))
            missing = sorted({s for r in verbs.values() for s in _sets(r) if not _shown(s, k)})
            if missing:
                probs.append(Problem("gap", kname, f"recipe states it can't show: {', '.join(missing)}"))
            if k.has("food"):
                own = sorted(f for f in k.group("food") if f not in stages)
                if own:
                    probs.append(Problem("gap", kname, f"foods on the default cook stages: {', '.join(own)}"))
            for kind, model in k.models.items():
                label = kind.replace("_", " ")
                if label not in kinds and kind not in kinds:
                    probs.append(Problem("error", kname, f"3D model for {kind!r}, not a kind here"))
            if k.models and k.has("food"):
                sym = self.kitchens.get("symbolic")
                for kind in k.models:
                    label = kind.replace("_", " ")
                    if sym and sym.has("food") and label in sym.group("food") and label not in k.group("food"):
                        probs.append(Problem("error", kname, f"{label!r} has a 3D model but never cooks here (not in food)"))
        return probs


def _sets(rule: dict) -> list[str]:
    """The states a verb sets, as 'property' or 'property=value' (a value from params counts as the property)."""
    out = []
    for prop, val in (rule.get("sets") or {}).items():
        out.append(prop if isinstance(val, bool) or (isinstance(val, str) and val.startswith("$")) else f"{prop}={val}")
    return out


def _shown(state: str, k: Kitchen) -> bool:
    return state in k.represents or state.split("=")[0] in k.represents


def _read(name: str) -> Library:
    path = ROOT / name / "library.yaml"
    if not path.exists():
        raise LibraryError(f"no library {name!r} (have: {', '.join(available())})")
    raw = yaml.safe_load(path.read_text())
    lib = Library(raw.get("name") or name, path, raw)
    for kname, rel in (raw.get("kitchens") or {}).items():
        lib.kitchens[kname] = Kitchen(kname, yaml.safe_load(lib.file(rel).read_text()) or {})
    return lib


def gated_tools() -> frozenset[str]:
    """Every tool some library offers only to its own runs (see Library.tools)."""
    out: set[str] = set()
    for name in available():
        out |= set((yaml.safe_load((ROOT / name / "library.yaml").read_text()) or {}).get("tools") or ())
    return frozenset(out)


@lru_cache(maxsize=None)
def load(name: str | None = None) -> Library:
    """The library (default: the selected one), checked. Strict ones refuse to load with errors."""
    name = name or selected()
    lib = _read(name)
    if lib.strict:
        errors = [p for p in lib.check() if p.level == "error"]
        if errors:
            raise LibraryError(f"library {name!r} is not coherent:\n" + "\n".join(f"  {p}" for p in errors))
    if name == selected():
        os.environ[ENV] = name   # subprocesses use the same library
    return lib


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "list"])
    ap.add_argument("name", nargs="?")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n in available():
            raw = yaml.safe_load((ROOT / n / "library.yaml").read_text())
            print(f"{n:10} {'strict' if raw.get('strict') else '      '}  {raw.get('description', '')}")
        return 0
    lib = _read(a.name or selected())
    probs = lib.check()
    errors = [p for p in probs if p.level == "error"]
    print(f"library {lib.name} ({lib.path.parent}){' strict' if lib.strict else ''}")
    print(f"  verbs  {lib.verbs_path}")
    for k in lib.kitchens:
        print(f"  {k:8} skills {lib.skills_path(k) if k in lib.raw.get('skills', {}) else '-'}")
    print(f"  timing {lib.timing_path}\n")
    for p in sorted(probs, key=lambda p: (p.level != "error", p.where)):
        print(f"  {p}")
    print(f"\n{len(errors)} errors, {len(probs) - len(errors)} gaps"
          + (" (strict: it would not load)" if errors and lib.strict else ""))
    return 1 if errors and lib.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
