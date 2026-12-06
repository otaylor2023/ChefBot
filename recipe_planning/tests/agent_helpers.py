"""Hand-reviewed intermediate data for focused checker tests (no extraction in the loop, so an extraction error
cannot mask a checker defect)."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipe_agent.capability import load_profile  # noqa: E402
from recipe_agent.contracts import EquipmentReq, RecipeCandidate, SourceStep  # noqa: E402
from recipe_agent.extract import parse_ingredient  # noqa: E402
from recipe_agent.snapshot import normalize_snapshot  # noqa: E402

FIX = ROOT / "fixtures"


def cand(lines, steps=(("Heat the oil in a skillet over medium heat.", ["heat"]),), servings=2, title="Test Recipe",
         equipment=("stovetop", "skillet"), total=20, cid="r_test"):
    return RecipeCandidate(
        id=cid, url=f"https://recipes.fixture.test/{cid}", title=title, fetched_at="2026-12-05T00:00:00Z",
        content_hash="0" * 64, source_kind="json-ld", servings=servings, total_time_min=total,
        ingredients=[parse_ingredient(n, l) for n, l in enumerate(lines, 1)],
        equipment=[EquipmentReq(name=e, how="mentioned", evidence=f"uses a {e}") for e in equipment],
        steps=[SourceStep(id=f"s{n}", text=t, operations=ops) for n, (t, ops) in enumerate(steps, 1)])


def kitchen(ingredients, equipment=("stovetop", "skillet", "knife", "cutting board"), staples=("salt", "pepper", "olive oil",
            "vegetable oil", "water"), version=1, profile="home_cook", **kw):
    return normalize_snapshot({"id": "k-test", "version": version, "captured_at": "2026-12-05T00:00:00Z",
                               "capability_profile": profile, "ingredients": list(ingredients),
                               "equipment": list(equipment), "staples": list(staples), **kw})


HOME = load_profile("home_cook")
SIM = load_profile("chefbot_sim")
REAL = load_profile("chefbot_real")
