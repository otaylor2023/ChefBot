#!/usr/bin/env python
"""A dish's name -> a recipe from the web -> steps -> a ChefBot job.

  python find_recipe.py "uova in purgatorio"                       # search + fetch: the candidates, the chosen recipe
  python find_recipe.py "uova in purgatorio" --steps               # + extract it into steps (run_recipe's pipeline)
  python find_recipe.py "uova in purgatorio" --steps --job         # + compile the steps into a ChefBot job (to_job)
  python find_recipe.py "uova in purgatorio" --pick 2 --steps      # use the 2nd ranked page instead of the 1st

Writes runs/find/<date>_<dish>/:
  search.json       the search call: system prompt, user message, raw reply, cited URLs, usage, latency
  candidates.json   every candidate URL: fetched or not, recipe data or not, title, counts, name match, why kept/dropped
  recipe.orig.txt   the chosen page's recipe in its own language (+ recipe.meta.json: URL, times, yield)
  translate.json    the translation call (request, reply, cost) and whether every ingredient and step survived
  recipe.txt        the recipe in English, as the extractor sees it (the original with --no-translate)
  steps/            with --steps: run_recipe's run folder (result.json, actions.json, report.html)
  job.yaml          with --job: the ChefBot job compiled from actions.json

Search: OpenRouter's web plugin (OPENROUTER_API_KEY). The recipe text is always the page's own schema.org Recipe data,
never the LLM's. Recipe text belongs to its authors: runs/ stays local; cite the URL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from fetch_recipes import slug
from recipe_ir.find import DEFAULT_SEARCH_MODEL, find_recipe

DEFAULT_STEPS_MODEL = "openrouter:anthropic/claude-sonnet-5.5"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dish", help="the dish's name, in any language")
    ap.add_argument("-k", type=int, default=8, help="candidate pages to ask the search for")
    ap.add_argument("--search-model", default=DEFAULT_SEARCH_MODEL, help="OpenRouter model id with web search")
    ap.add_argument("--pick", type=int, default=1, help="which ranked page to use (1 = best)")
    ap.add_argument("--no-translate", action="store_true", help="extract from the page's own language (the checker reads English)")
    ap.add_argument("--steps", action="store_true", help="extract the chosen recipe into steps")
    ap.add_argument("--steps-model", default=DEFAULT_STEPS_MODEL, help="run_recipe's --model spec")
    ap.add_argument("--job", action="store_true", help="compile the steps into a ChefBot job (implies --steps)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between page fetches (be polite)")
    ap.add_argument("--out", default="runs/find")
    a = ap.parse_args(argv)
    a.steps = a.steps or a.job

    run = Path(a.out) / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{slug(a.dish)}"
    run.mkdir(parents=True, exist_ok=True)

    print(f"searching the web for: {a.dish}  ({a.search_model})")
    res = find_recipe(a.dish, k=a.k, model=a.search_model, delay=a.delay)
    (run / "search.json").write_text(json.dumps(res.search, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (run / "candidates.json").write_text(json.dumps(res.to_json()["candidates"], indent=1, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    cost = (res.search.get("usage") or {}).get("cost")
    print(f"search: {len(res.candidates)} pages proposed, {len(res.kept)} with recipe data"
          f"  ({res.search['latency_s']} s{f', ${cost:.4f}' if cost else ''})")
    for c in res.candidates:
        mark = "KEEP" if c.kept else "drop"
        print(f"  {mark}  {c.url}")
        print(f"        {c.title or '-'}  |  match {c.match:.0%}  {c.n_ingredients} ingredients  {c.n_steps} steps  |  {c.reason}")
    if not res.kept:
        print(f"\nno page with recipe data: see {run / 'candidates.json'}")
        return 1
    if not 1 <= a.pick <= len(res.kept):
        print(f"--pick {a.pick}: only {len(res.kept)} pages kept")
        return 1
    chosen = res.kept[a.pick - 1]
    (run / "recipe.txt").write_text(chosen.doc.text, encoding="utf-8")
    (run / "recipe.meta.json").write_text(json.dumps({"dish": a.dish, "url": chosen.url, "title": chosen.title,
                                                      **chosen.hints}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nchosen ({a.pick} of {len(res.kept)}): {chosen.title}\n  {chosen.url}\n")
    print(chosen.doc.text)

    doc = chosen.doc
    if not a.no_translate:
        from recipe_ir.find import translate
        (run / "recipe.orig.txt").write_text(chosen.doc.text, encoding="utf-8")
        doc, tr = translate(chosen.doc, model=a.search_model)
        (run / "translate.json").write_text(json.dumps(tr, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        (run / "recipe.txt").write_text(doc.text, encoding="utf-8")
        cost = (tr.get("usage") or {}).get("cost")
        o, e = tr["original"], tr["english"]
        print(f"translated to English ({tr['latency_s']} s{f', ${cost:.4f}' if cost else ''}): "
              f"{o['ingredients']} -> {e['ingredients']} ingredients, {o['steps']} -> {e['steps']} steps"
              + ("" if tr["same_shape"] else "   WARNING: the counts changed; compare recipe.orig.txt and recipe.txt"))
        print()
        print(doc.text)

    if a.steps:
        from recipe_ir.llm_extractor import make_extractor
        from recipe_ir.recipe_pipeline import run_pipeline
        from recipe_ir.runio import result_json, save_run
        print(f"\nextracting steps with {a.steps_model} ...")
        result = run_pipeline(doc, make_extractor(a.steps_model), repair=True)
        steps_dir = save_run(result, "steps", run)
        data, v = result_json(result), result.final.validation
        print(f"status: {data['summary']['status']}   repair: {result.repair_decision}   "
              f"quotes verified: {data['summary']['grounding_rate']:.0%}   cost: ${data['usage']['cost_usd']}")
        if v.recipe:
            for st in v.recipe.steps:
                print(f"  {st.id:>4} {st.verb + ('/' + st.style if st.style else ''):16} "
                      f"{', '.join(i.ref for i in st.inputs):40} -> {st.output or '':14} {(st.evidence.quote or '')[:70]!r}")
        print(f"steps: {steps_dir}")

        if a.job:
            from recipe_ir.to_job import compile_job
            actions = json.loads((steps_dir / "actions.json").read_text())
            if not (actions.get("instructions") or {}).get("steps"):
                print("no steps to compile")
                return 1
            job = compile_job(actions, slug(a.dish))
            job.setdefault("source", {})["url"] = chosen.url
            (run / "job.yaml").write_text(yaml.safe_dump(job, sort_keys=False, allow_unicode=True, width=120),
                                          encoding="utf-8")
            print(f"\nJOB ({len(job.get('steps', []))} steps): {run / 'job.yaml'}")
            for s in job.get("steps", []):
                print(f"  {s['id']:>4} {s['goal'][:70]:70} | done_when: {s.get('done_when', '')[:60]}")
    print(f"\nrun: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
