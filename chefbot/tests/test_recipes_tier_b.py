"""Tier B recipes: RoboCasa jobs that need only existing RoboCasa models plus the chefbot library's kinds, models
and timings (5 Dec 2026). Jack's library is left as it was."""

import subprocess
import sys
from pathlib import Path

import yaml

from chefbot import library
from chefbot.scripts.scripted_cook import SCRIPTS

REPO = Path(__file__).resolve().parents[1].parent
JOBS = REPO / "chefbot" / "jobs"
TIER_B = ["salsiccia_e_funghi", "web_salsiccia_e_funghi", "patate_in_padella", "web_patate_in_padella",
          "roasted_vegetables", "seared_chicken", "hot_dog", "fruit_plate"]


def test_every_tier_b_job_has_a_robocasa_section_whose_foods_cook_with_the_chefbot_library():
    rc = library.load("chefbot").kitchen("robocasa")
    food, models = rc.group("food"), rc.models
    for name in TIER_B:
        job = yaml.safe_load((JOBS / f"{name}.yaml").read_text())
        spec = job["robocasa"]
        assert spec["success"]["require"], name
        for obj in spec["objects"]:
            label = obj["category"].replace("_", " ")
            assert label in rc.all_kinds(), (name, label)
            if obj["category"] in models:
                assert obj["model"] == models[obj["category"]], (name, obj)
        assert any(o["category"].replace("_", " ") in food for o in spec["objects"]), name


def test_new_foods_cook_in_the_chefbot_library_and_jack_is_unchanged():
    chef, jack = library.load("chefbot"), library.load("jack")
    stages = yaml.safe_load(chef.timing_path.read_text())["cooking"]
    for f in ("zucchini", "bell pepper", "asparagus", "onion", "chicken breast", "fish", "shrimp", "potato"):
        assert f in chef.kitchen("robocasa").group("food") and f in stages
    assert "zucchini" not in jack.kitchen("robocasa").group("food")
    assert "zucchini" not in yaml.safe_load(jack.timing_path.read_text())["cooking"]
    assert set(jack.kitchen("robocasa").models) == {"egg", "tomato", "sausage", "steak", "mushroom", "corn", "pan",
                                                     "bowl", "plate", "wooden_spoon"}


def test_every_tier_b_job_cooks_by_script_in_the_symbolic_kitchen(tmp_path):
    names = [n for n in TIER_B if n in SCRIPTS]
    assert names == TIER_B
    p = subprocess.run([sys.executable, "-m", "chefbot.scripts.scripted_cook", *names, "--env", "symbolic",
                        "--library", "chefbot", "--out", str(tmp_path)], cwd=REPO, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
