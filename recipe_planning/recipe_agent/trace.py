"""Structured trace: one TraceEvent per actual operation (parse, search, fetch, extract, check, revise, rank,
select, export), written as JSONL as it happens. Summaries state the decision and its evidence; nothing here
records or invents model reasoning."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .contracts import EvidenceRef, TraceEvent


class Tracer:
    def __init__(self, run_id: str, path: Path | None = None):
        self.run_id, self.path, self.events, self._n = run_id, path, [], 0
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def event(self, stage: str, summary: str, *, parent: str | None = None, candidate_id: str | None = None,
              constraint_ids: list[str] | None = None, input: Any = None, output: Any = None,
              evidence: list[EvidenceRef] | None = None, error: str | None = None, t0: float | None = None,
              cost_usd: float | None = None, meta: dict | None = None) -> str:
        self._n += 1
        eid = f"e{self._n:04d}"
        ev = TraceEvent(run_id=self.run_id, event_id=eid, parent_id=parent, stage=stage,
                        ts=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), summary=summary,
                        candidate_id=candidate_id, constraint_ids=constraint_ids or [], input=input, output=output,
                        evidence=evidence or [], error=error,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2) if t0 is not None else None,
                        cost_usd=cost_usd, meta=meta)
        self.events.append(ev)
        if self.path:
            with self.path.open("a") as f:
                f.write(ev.model_dump_json() + "\n")
        return eid


def load_trace(path: Path) -> list[TraceEvent]:
    return [TraceEvent.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def dump(obj) -> Any:
    return json.loads(obj.model_dump_json()) if hasattr(obj, "model_dump_json") else obj
