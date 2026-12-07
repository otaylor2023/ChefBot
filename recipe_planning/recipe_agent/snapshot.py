"""Kitchen snapshot files (JSON). Shorthand amounts ("500 g", 6, "2 cans") become Quantity; null stays unknown."""
from __future__ import annotations
import json
from pathlib import Path
from .contracts import KitchenSnapshot
from .quantities import parse_kitchen_quantity


def normalize_snapshot(raw: dict) -> KitchenSnapshot:
    raw = json.loads(json.dumps(raw))
    for n, it in enumerate(raw.get("ingredients", []), 1):
        it.setdefault("id", f"k{n}")
        q = it.get("quantity")
        if q is not None and not isinstance(q, dict):
            it["quantity"] = parse_kitchen_quantity(q).model_dump() if parse_kitchen_quantity(q) else None
    for n, e in enumerate(raw.get("equipment", []), 1):
        if isinstance(e, str):
            raw["equipment"][n - 1] = e = {"name": e}
        e.setdefault("id", f"e{n}")
    return KitchenSnapshot.model_validate(raw)


def load_snapshot(path: str | Path) -> KitchenSnapshot:
    return normalize_snapshot(json.loads(Path(path).read_text()))
