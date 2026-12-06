"""Thin adapter to the existing extractor: recipe text -> recipe_ir.api.interpret(...). No second extractor.

make_interpreter(model)       live model through recipe_ir.llm_extractor.make_extractor (OPENAI_API_KEY /
                              OPENROUTER_API_KEY / Ollama), with usage metering for the run budget.
ReplayInterpreter(mapping)    recorded extractions (gold/silver Recipe IR JSON) keyed by recipe title, for tests
                              and offline demos. A title with no recording -> None (the cue pre-screen is used).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from recipe_ir.api import interpret
from recipe_ir.llm_extractor import BaseExtractor, ReplayExtractor, make_extractor
from recipe_ir.runio import cost_usd


class UsageMeter(BaseExtractor):
    """Wraps an extractor and sums usage over its calls (extract, retry, repair)."""

    def __init__(self, inner: BaseExtractor):
        self.inner, self.model = inner, getattr(inner, "model", "?")
        self.calls, self.input_tokens, self.output_tokens, self.cost = 0, 0, 0, 0.0
        self.latency_s, self.reasoning_tokens, self.cost_source = 0.0, 0, set()
        self.served: list[dict] = []
        self.errors: list[str] = []
        self.raws: list[str] = []       # raw responses of the current interpret() call, in order (for recording)

    def _note(self, call):
        self.calls += 1
        u = call.usage
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens
        self.reasoning_tokens += u.reasoning_tokens
        self.latency_s += u.latency_s
        if u.cost_usd is not None:
            c = u.cost_usd
            self.cost_source.add("provider-reported")
        else:
            c = cost_usd(u.model, u.input_tokens, u.output_tokens)
            self.cost_source.add("pricing table" if c is not None else "unknown")
        self.cost += c or 0.0
        s = getattr(self.inner, "last_served", None)
        if s and s not in self.served:
            self.served.append(dict(s))
        if call.error:
            self.errors.append(call.error[:200])
        self.raws.append(call.raw or "")
        return call

    def extract(self, source, retry=False, prev_error=None):
        return self._note(self.inner.extract(source, retry=retry, prev_error=prev_error))

    def repair(self, source, previous, findings):
        return self._note(self.inner.repair(source, previous, findings))

    def totals(self) -> dict:
        return {"model_requested": self.model, "served": self.served, "calls": self.calls,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens, "latency_s": round(self.latency_s, 2),
                "cost_usd": round(self.cost, 6), "cost_source": sorted(self.cost_source), "errors": self.errors}


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Interpreter:
    """callable(text) -> recipe_ir Interpretation | None, with .meter for usage.
    record_dir: if set, every model response is saved as <record_dir>/<sha16(text)>_<n>.json so a replay can
    reproduce the extraction without calling the model (RecordedInterpreter)."""

    def __init__(self, model: str, reasoning_effort: str | None = None, record_dir: Path | None = None):
        self.meter = UsageMeter(make_extractor(model, reasoning_effort=reasoning_effort))
        self.model = model
        self.record_dir = record_dir

    def __call__(self, text: str):
        self.meter.raws = []
        out = interpret(text, extractor=self.meter)
        if self.record_dir is not None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            k = text_key(text)
            for n, raw in enumerate(self.meter.raws):
                (self.record_dir / f"{k}_{n}.json").write_text(raw)
            (self.record_dir / f"{k}.meta.json").write_text(json.dumps(
                {"model": self.model, "served": self.meter.served, "calls": len(self.meter.raws)}))
        return out


class RecordedInterpreter:
    """Replays model responses recorded by Interpreter(record_dir=...). A page with no recording returns None and
    is counted in .missing (the cue pre-screen is then used, and the trace says so)."""

    def __init__(self, record_dir: Path):
        self.record_dir = Path(record_dir)
        self.meter = None
        meta = sorted(self.record_dir.glob("*.meta.json"))
        self.model = "recorded:" + (json.loads(meta[0].read_text())["model"] if meta else "?")
        self.missing = 0

    def __call__(self, text: str):
        k = text_key(text)
        paths = sorted(self.record_dir.glob(f"{k}_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if not paths:
            self.missing += 1
            return None
        return interpret(text, extractor=ReplayExtractor(paths))


class ReplayInterpreter:
    def __init__(self, mapping: dict[str, Path]):
        self.mapping = {k.strip().lower(): Path(v) for k, v in mapping.items()}
        self.meter = None
        self.model = "replay"

    def __call__(self, text: str):
        title = text.strip().splitlines()[0].strip().lower() if text.strip() else ""
        path = self.mapping.get(title)
        if path is None:
            return None
        return interpret(text, extractor=ReplayExtractor([path]))


def gold_replay_interpreter(root: Path) -> ReplayInterpreter:
    """The recipes/gold/*.gold.json human extractions, keyed by the first line (title) of recipes/<name>.txt."""
    m = {}
    for g in (root / "recipes" / "gold").glob("*.gold.json"):
        txt = root / "recipes" / (g.name.removesuffix(".gold.json") + ".txt")
        if txt.exists():
            m[txt.read_text().strip().splitlines()[0]] = g
    return ReplayInterpreter(m)
