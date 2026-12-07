"""Which request parser the application uses, chosen explicitly: RECIPE_PARSER = model (default) | rules.

model = one model call over the whole conversation (request_llm_explore, prompt explore-v2), then deterministic
validation (schema, time limits grounded in the text, negated cuisines/ingredients) and the rule parser as a safety
floor for hard restrictions, uncheckable hard requirements, blocking questions and meal history. A failed or
over-budget model call is an ERROR shown to the user: there is no silent fallback to the rules.
rules = the deterministic baseline (request.parse_request + update_request)."""
from __future__ import annotations
import os
from pathlib import Path

from . import model_budget
from .request import apply_structured, parse_request, update_request

EST_PARSE_USD = 0.002


def parser_choice(explicit: str | None = None) -> str:
    p = (explicit or os.environ.get("RECIPE_PARSER") or "model").strip().lower()
    if p not in ("model", "rules"):
        raise RuntimeError(f"RECIPE_PARSER={p!r} is not 'model' or 'rules'")
    return p


def parse_conversation(turns: list[str], answers: dict | None = None, parser: str | None = None,
                       record_dir: Path | None = None):
    turns = [t for t in turns if t and t.strip()]
    rules = parse_request(turns[0])
    for t in turns[1:]:
        rules = update_request(rules, t)
    choice = parser_choice(parser)
    if choice == "rules":
        req, info = rules, {"parser": "rules (deterministic baseline)", "calls": [], "corrections": []}
    else:
        from .request_llm_explore import CONFIG_EXPLORE, ExploreModelParser, floor, validate
        model_budget.check(EST_PARSE_USD, "request parsing")
        p = ExploreModelParser(record_dir=record_dir, cap_usd=max(EST_PARSE_USD * 5, 0.01))
        try:
            req0 = p.parse_turns(turns)
        finally:
            for c in p.calls:
                model_budget.record("parse", c.get("cost_usd"), model=CONFIG_EXPLORE["model"], latency_s=c.get("latency_s"),
                                    error=c.get("error"))
        req1, fixes = validate(req0, turns)
        req, notes = floor(req1, rules, turns)
        c = p.calls[-1]
        info = {"parser": f"model ({CONFIG_EXPLORE['model']}, prompt {CONFIG_EXPLORE['prompt']}) + validation + rule floor",
                "calls": [{"purpose": "request parsing", "model": CONFIG_EXPLORE["model"], "served": c.get("served"),
                           "cost_usd": c.get("cost_usd"), "latency_s": c.get("latency_s"),
                           "input_tokens": c.get("input_tokens"), "output_tokens": c.get("output_tokens")}],
                "corrections": fixes + notes}
    if answers:
        req = apply_structured(req, answers)
    return req, info
