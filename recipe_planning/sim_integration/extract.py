"""Step 1 of the simulation integration: the recipe pipeline's own checks on a few corpus recipes.

For each URL (from the local catalog): Recipe IR extraction (Haiku via OpenRouter, shared IR cache: a recipe
already extracted costs $0), the kitchen / equipment / capability checks against the chefbot_sim kitchen and
profile, the planning handoff, and recipe_ir's instructions + feasibility (actions.json). Writes
sim_integration/recipes/<slug>/{handoff.json, actions.json}. No simulator here (bind_and_run.py does that).

    ~/.venvs/recipe_agent/bin/python sim_integration/extract.py
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from recipe_agent.envfile import load_env  # noqa: E402
load_env()
from recipe_agent import model_budget                                   # noqa: E402
from recipe_agent.capability import load_profile                         # noqa: E402
from recipe_agent.catalog import CatalogFetcher                          # noqa: E402
from recipe_agent.checks import evaluate                                 # noqa: E402
from recipe_agent.contracts import MealRequest                           # noqa: E402
from recipe_agent.extract import build_candidate                         # noqa: E402
from recipe_agent.handoff import build_handoff                           # noqa: E402
from recipe_agent.llm import Interpreter                                 # noqa: E402
from recipe_agent.snapshot import load_snapshot                          # noqa: E402

IR_MODEL = "openrouter:anthropic/claude-haiku-5.5"
RECIPES = json.loads((HERE / "recipes.json").read_text())


def slug(t):
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")[:48]


def main():
    from recipe_ir.actions import feasibility, instructions, load_skills
    from recipe_ir.adapters import from_text
    from recipe_ir.recipe_pipeline import validate
    from recipe_ir.schema import Recipe
    snap = load_snapshot(ROOT / "fixtures" / "kitchens" / "chefbot_sim.json")
    prof = load_profile("chefbot_sim")
    fetch = CatalogFetcher()
    spent0 = model_budget.spent_usd()
    for r in RECIPES:
        page = fetch.fetch(r["url"])
        assert page.body, f"{r['url']}: {page.error}"
        model_budget.check(0.02, f"Recipe IR extraction of {r['id']}")
        interp = Interpreter(IR_MODEL)
        cand = build_candidate(r["url"], page.body, interpreter=interp)
        model_budget.record("recipe_ir", interp.meter.totals().get("cost_usd"), model=IR_MODEL, candidate=r["id"])
        req = MealRequest(id=f"sim_{r['id']}", text=f"cook {cand.title}")
        rec = evaluate(cand, req, snap, prof)
        h = build_handoff(f"sim_{r['id']}", cand, rec, req, snap, prof, run_snapshot_ref=snap.ref())
        d = HERE / "recipes" / r["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "handoff.json").write_text(h.model_dump_json(indent=1))
        actions = None
        if cand.ir is not None:
            v = validate(Recipe.model_validate(cand.ir), from_text(cand.source_text))
            instr = instructions(v)
            actions = {"instructions": instr, "feasibility": feasibility(instr, load_skills("chefbot_sim"))}
            (d / "actions.json").write_text(json.dumps(actions, indent=1))
        print(f"{r['id']:<22} ir={cand.ir_status} label={rec.label} handoff={h.eligibility} "
              f"cached={interp.last.get('cached')} blockers={[b.explanation[:70] for b in h.remaining_blockers][:4]}")
    print(f"model spend this run: ${model_budget.spent_usd() - spent0:.4f}")


if __name__ == "__main__":
    main()
