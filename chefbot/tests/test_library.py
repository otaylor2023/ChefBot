"""Libraries (chefbot/libraries/<name>): one coherent choice of recipe verbs, robot skills per kitchen and kitchen
kinds and states, chosen with --library or CHEFBOT_LIBRARY. jack reproduces what ran before; chefbot is strict."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from chefbot import library

REPO = Path(__file__).resolve().parents[2]


def test_both_libraries_are_there_and_jack_is_the_default(monkeypatch):
    assert {"jack", "chefbot"} <= set(library.available())
    monkeypatch.delenv(library.ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["x"])
    assert library.selected() == "jack"


def test_the_command_line_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv(library.ENV, "jack")
    monkeypatch.setattr(sys, "argv", ["run_agent", "--task", "t.yaml", "--library", "chefbot"])
    assert library.selected() == "chefbot"
    monkeypatch.setattr(sys, "argv", ["run_agent", "--library=jack"])
    assert library.selected() == "jack"


def test_jack_reads_jacks_own_files():
    lib = library.load("jack")
    assert lib.verbs_path == REPO / "recipe_planning" / "recipe_ir" / "verbs.yaml"
    for kitchen in ("recipe", "symbolic", "robocasa"):
        assert lib.skills_path(kitchen) == REPO / "recipe_planning" / "skills" / "chefbot_sim.yaml"


def test_jack_kitchens_are_the_kinds_that_were_hard_coded():
    sym, rc = library.load("jack").kitchen("symbolic"), library.load("jack").kitchen("robocasa")
    assert sym.group("cookware") == {"pan", "pot", "kettle"}
    assert len(sym.group("food")) == 24 and "cracked egg" in sym.group("food")
    assert sym.accepts()["bowl"] == sym.group("food")          # the second of world.py's two bowl entries
    assert sym.accepts()["trash can"] is None and sym.accepts()["egg cracker"] == {"egg"}
    assert rc.group("containers") == rc.group("cookware") | {"bowl", "mug", "cup", "fridge", "microwave", "oven",
                                                               "dishwasher", "sink", "toaster"}
    assert "lamb chop" in rc.group("food") and rc.models["pan"] == "pan/pan_24"


def test_the_strict_library_is_coherent():
    errors = [p for p in library.load("chefbot").check() if p.level == "error"]
    assert errors == []


def test_jack_reports_the_known_gaps_but_loads():
    found = {str(p) for p in library.load("jack").check() if p.level == "error"}
    assert any("crack is partial but this kitchen can't show 'form=cracked'" in p for p in found)   # RoboCasa
    assert library.load("jack").name == "jack"


def _copy(tmp_path, name="broken"):
    shutil.copytree(library.ROOT / "chefbot", tmp_path / name)
    return tmp_path / name


def test_a_strict_library_refuses_a_skill_whose_state_the_kitchen_cannot_show(tmp_path, monkeypatch):
    lib = _copy(tmp_path)
    skills = yaml.safe_load((lib / "skills_robocasa.yaml").read_text())
    skills["verbs"]["crack"] = {"status": "supported"}       # RoboCasa has no cracked state
    (lib / "skills_robocasa.yaml").write_text(yaml.safe_dump(skills))
    monkeypatch.setattr(library, "ROOT", tmp_path)
    library.load.cache_clear()
    try:
        with pytest.raises(library.LibraryError, match="crack is supported but this kitchen can't show 'form=cracked'"):
            library.load("broken")
    finally:
        library.load.cache_clear()


def test_a_kind_list_that_names_a_missing_group_is_an_error(tmp_path, monkeypatch):
    lib = _copy(tmp_path)
    k = yaml.safe_load((lib / "kitchen_symbolic.yaml").read_text())
    k["accepts"]["plate"] = ["$fruit"]
    (lib / "kitchen_symbolic.yaml").write_text(yaml.safe_dump(k))
    monkeypatch.setattr(library, "ROOT", tmp_path)
    assert any("no group $fruit" in str(p) for p in library._read("broken").check())


def test_recipe_planning_follows_the_same_choice(monkeypatch):
    sys.path.insert(0, str(REPO / "recipe_planning"))
    try:
        from recipe_ir import library as recipe_library
    finally:
        sys.path.pop(0)
    monkeypatch.delenv(library.ENV, raising=False)
    assert recipe_library.verbs_path() == recipe_library.OWN_VERBS
    monkeypatch.setenv(library.ENV, "chefbot")
    assert recipe_library.verbs_path() == library.load("chefbot").verbs_path
    assert recipe_library.skills_path() == library.load("chefbot").skills_path("recipe")


def test_a_run_under_the_chefbot_library_builds_its_kitchen_from_it():
    code = ("from chefbot.environments.symbolic import world; from chefbot.scripts import web_job; "
            "print(world.TIMING_PATH.parent.name, len(world.FOOD), sorted(web_job.SERVE))")
    env = {**os.environ, library.ENV: "chefbot"}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split()[:2] == ["chefbot", "35"]   # jack's 24 + the Tier B recipes' 11 (5 Dec 2026)
