"""Deterministic spend control for every model call the application makes (request parsing, Recipe IR extraction).
A JSON-lines ledger records each call's actual cost; check() refuses a call that would push the total past the cap.
Cap: RECIPE_MODEL_BUDGET_USD (default 5.00). The ledger is local run data (git-ignored with runs/)."""
from __future__ import annotations
import json
import os
import threading
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "runs" / "model_spend.jsonl"
_LOCK = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def cap_usd() -> float:
    return float(os.environ.get("RECIPE_MODEL_BUDGET_USD") or 5.0)


def spent_usd() -> float:
    if not LEDGER.exists():
        return 0.0
    return round(sum(json.loads(l).get("cost_usd") or 0.0 for l in LEDGER.read_text().splitlines() if l.strip()), 6)


def check(estimate_usd: float, what: str) -> None:
    s, c = spent_usd(), cap_usd()
    if s + estimate_usd > c:
        raise BudgetExceeded(f"model budget: {what} (~${estimate_usd:.3f}) would exceed the cap "
                             f"(${s:.3f} spent of ${c:.2f}); raise RECIPE_MODEL_BUDGET_USD or use the rule parser")


def record(kind: str, cost_usd: float | None, **meta) -> None:
    with _LOCK:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind,
                                "cost_usd": round(cost_usd or 0.0, 6), **meta}) + "\n")


def status() -> dict:
    return {"spent_usd": spent_usd(), "cap_usd": cap_usd()}
