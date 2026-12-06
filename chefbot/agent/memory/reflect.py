"""The reflection turn: at the end of a run with a lessons file, the agent is asked once to write down what a future run
should know, with note_lesson. One LLM call, offered only note_lesson; the notes go into the lessons file with the
counts that the harness records anyway (lessons.py).

What it sees: the request, how the run ended (the agent's own outcome, never ground truth), the run's counts per skill
and kind of thing, its actions in order (compact), and the notes past runs already wrote (so it does not repeat them).
There is no fixed number of lessons: it is asked only for what a future run would otherwise learn by failing, and zero
is a fine answer. The per-run cap of note_lesson (10) still holds; what each later run is shown is filtered and capped
when it is read (LessonStore.lines)."""

from __future__ import annotations

import json
from pathlib import Path

from chefbot.agent.memory.lessons import LiveLessons, _stat_text

PROMPT = """The run is over. You are writing notes for a future robot run in a kitchen like this one, which will not \
remember this run except through these notes.

Call note_lesson once per lesson, for what went wrong and why, and for what worked (especially a fix after failures). \
Each lesson is one sentence about kinds of things and places (an egg, a pan on a burner), not this kitchen's ids. \
Write only what a future run would otherwise have to learn again by failing or by trying; do not restate the task, \
generic advice, or the notes already written below. If there is nothing worth writing, write nothing and reply "none"."""


def run_summary(request: str, outcome: str, summary: str, live: LiveLessons, actions: list[dict], max_actions: int = 60) -> str:
    """What the reflection turn is shown (text)."""
    lines = [f"REQUEST: {request}", f"HOW THE RUN ENDED: {outcome}" + (f": {summary}" if summary else "")]
    stats = sorted(live.run.stats.items(), key=lambda ks: (ks[1]["ok"] == ks[1]["n"], -ks[1]["n"]))
    if stats:
        lines.append("THIS RUN, PER SKILL AND KIND OF THING (failed first):")
        lines += [f"  {_stat_text(k, s)}" for k, s in stats]
    if actions:
        shown = actions[-max_actions:]
        lines.append(f"ACTIONS IN ORDER ({len(actions)}{', last ' + str(len(shown)) if len(shown) < len(actions) else ''}):")
        for a in shown:
            res = a.get("result") or {}
            mark = "ok" if res.get("success") else f"ERR {res.get('error')}"
            args = ", ".join(f"{k}={json.dumps(v)}" for k, v in (a.get("args") or {}).items())
            lines.append(f"  {a.get('turn', '?')}. {a.get('tool')}({args}) {mark}: {str(res.get('message', ''))[:120]}")
    notes = [n["text"] for n in live.store.notes]
    lines.append("NOTES ALREADY WRITTEN BY PAST RUNS:" if notes else "NOTES ALREADY WRITTEN BY PAST RUNS: none")
    lines += [f"  - {t}" for t in notes[-20:]]
    return "\n".join(lines)


def note_lesson_schema(tools_dir: Path | None = None) -> dict:
    """The tool as the agent sees it during the run (chefbot/tools/memory/note_lesson.yaml)."""
    import yaml

    path = (tools_dir or Path(__file__).resolve().parents[2] / "tools" / "memory") / "note_lesson.yaml"
    spec = yaml.safe_load(path.read_text())
    return {"type": "function", "function": {
        "name": spec["name"], "description": " ".join(spec["description"].split()),
        "parameters": {"type": "object", "properties": spec["parameters"], "required": spec.get("required", [])}}}  # fmt: skip


def reflect(llm, live: LiveLessons, request: str, outcome: str, summary: str, actions: list[dict],
            run_dir: Path | None = None, turn: int | None = None, t: float | None = None) -> dict:  # fmt: skip
    """Ask once; run each note_lesson call. Returns {"notes": [...], "cost_usd", "tokens", "error"}. Never raises: a
    failed reflection must not lose the run's counts."""
    from chefbot.agent.loop.llm import parse_arguments

    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": run_summary(request, outcome, summary, live, actions)}]  # fmt: skip
    out = {"notes": [], "refused": [], "cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "error": None, "text": None}
    try:
        reply = llm.chat(messages, tools=[note_lesson_schema()], parallel_tool_calls=True)
    except Exception as exc:  # noqa: BLE001 (an API error, a key limit: keep the counts, note the failure)
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    else:
        out.update(cost_usd=reply.cost_usd, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                   text=reply.text)  # fmt: skip
        for call in reply.tool_calls:
            if call.name != "note_lesson":
                continue
            try:
                text = parse_arguments(call).get("text", "")
            except Exception:  # noqa: BLE001
                text = ""
            result = live.tools.note_lesson(text)
            (out["notes"] if result.success else out["refused"]).append(text if result.success else f"{text!r}: {result.message}")
    if run_dir is not None:  # one "reflection" record in run.jsonl (the run's log is closed by now) and the request
        with (Path(run_dir) / "run.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": t, "turn": turn, "kind": "reflection", **out}, default=str) + "\n")
        (Path(run_dir) / "reflection.json").write_text(json.dumps({"messages": messages, **out}, indent=1, default=str))
    return out
