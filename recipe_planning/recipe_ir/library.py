"""Which verbs.yaml and skills profile this package uses.

With CHEFBOT_LIBRARY unset: this package's own recipe_ir/verbs.yaml and skills/chefbot_sim.yaml, exactly as before.
With CHEFBOT_LIBRARY=<name>: the files that ChefBot library names (ChefBot/chefbot/libraries/<name>/library.yaml:
recipe.verbs, skills.recipe). The "jack" library names this package's own files, so it changes nothing.
Kept free of any chefbot import, so recipe_planning still runs on its own.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OWN_VERBS = HERE / "verbs.yaml"
OWN_SKILLS = HERE.parent / "skills" / "chefbot_sim.yaml"
LIBRARIES = HERE.parents[1] / "chefbot" / "libraries"


def name() -> str | None:
    return os.environ.get("CHEFBOT_LIBRARY") or None


def _entry(*keys: str) -> Path | None:
    n = name()
    if not n:
        return None
    manifest = LIBRARIES / n / "library.yaml"
    if not manifest.exists():
        raise FileNotFoundError(f"CHEFBOT_LIBRARY={n}: no {manifest}")
    v = yaml.safe_load(manifest.read_text())
    for k in keys:
        v = (v or {}).get(k)
    return (manifest.parent / v).resolve() if v else None


def verbs_path() -> Path:
    return _entry("recipe", "verbs") or OWN_VERBS


def skills_path() -> Path:
    return _entry("skills", "recipe") or OWN_SKILLS
