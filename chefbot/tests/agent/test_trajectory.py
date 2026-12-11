"""The trajectory a run leaves: one `turn` record per pass of the agent loop, whatever happened in it, and the run's
inputs and outputs in its folder (job.yaml, memory in and out, the score). No LLM: a scripted client."""

import json
from pathlib import Path

from chefbot.agent.harnesses.plan_loop.context import ContextBuilder
from chefbot.agent.loop.llm import LLMError, LLMResponse, ToolCall
from chefbot.scripts import run_agent
from chefbot.tests.agent.test_memory import REPO


class Script:
    """Each item: ("call", name, args), ("text", words) for a reply with no tool call, or ("error",) for an API error."""

    def __init__(self, items):
        self.items, self.i = items, 0

    def chat(self, messages, tools=None, **kw):
        item = self.items[min(self.i, len(self.items) - 1)]
        self.i += 1
        if item[0] == "error":
            raise LLMError("HTTP 529: overloaded")
        if item[0] == "text":
            return LLMResponse(item[1], [], prompt_tokens=100, completion_tokens=5, cost_usd=0.001, model="fake")
        return LLMResponse("reason", [ToolCall(f"c{self.i}", item[1], json.dumps(item[2]))], prompt_tokens=100,
                           completion_tokens=10, cost_usd=0.002, model="fake")  # fmt: skip


def _records(run_dir):
    return [json.loads(x) for x in (Path(run_dir) / "run.jsonl").read_text().splitlines()]


def test_every_turn_of_the_loop_is_in_the_trajectory(tmp_path):
    script = Script([("call", "detect", {}), ("text", "thinking aloud"), ("error",), ("call", "nearby", {}),
                     ("call", "finish", {"summary": "x", "abandon": True})])  # fmt: skip
    memory, lessons = tmp_path / "kitchen.yaml", tmp_path / "lessons.json"
    r = run_agent.run(REPO / "chefbot/jobs/seq_mug_B.yaml", 0, tmp_path / "runs", llm=script, operator=lambda x: "abort",
                      quiet=True, env="symbolic", noise="off", memory=memory, lessons=lessons, reflect=False)  # fmt: skip
    run_dir = Path(r["run_dir"])
    turns = [x for x in _records(run_dir) if x["kind"] == "turn"]
    assert [t["turn"] for t in turns] == [1, 2, 3, 4, 5]  # every pass, in order
    assert [t["phase"] for t in turns] == ["action", "reprompt", "llm_error", "action", "action"]
    assert turns[0]["called"] == "detect" and turns[0]["ok"] is True and turns[0]["llm"]["prompt_tokens"] == 100
    assert turns[1]["llm"]["text"] == "thinking aloud" and turns[1]["llm"]["tool_calls"] == []
    assert "529" in turns[2]["llm"]["error"] and (run_dir / turns[2]["request"]).exists()  # its prompt is kept too
    for t in turns:
        ctx = t["context"]
        assert ctx["system_chars"] > 1000 and ctx["task_state_chars"] > 0 and t["wall_at"] and "sim_t1" in t
    assert turns[3]["context"]["window_turns"] == [1, 2]  # the action and the re-prompt; the error added nothing

    start = json.loads((run_dir / "start.json").read_text())
    assert len(start["task_sha256"]) == 64 and (run_dir / "job.yaml").read_bytes() == (REPO / "chefbot/jobs/seq_mug_B.yaml").read_bytes()
    assert start["command"] and "python" in start["versions"]
    assert (run_dir / "memory_out.yaml").exists() and (run_dir / "lessons_out.json").exists()
    assert not (run_dir / "memory_in.yaml").exists()  # a cold start: nothing to start from
    assert "score" in json.loads((run_dir / "end.json").read_text())

    r2 = run_agent.run(REPO / "chefbot/jobs/seq_mug_B.yaml", 0, tmp_path / "runs", llm=Script([("call", "finish", {"summary": "x", "abandon": True})]),
                       operator=lambda x: "abort", quiet=True, env="symbolic", noise="off", memory=memory, lessons=lessons, reflect=False)  # fmt: skip
    assert (Path(r2["run_dir"]) / "memory_in.yaml").exists() and (Path(r2["run_dir"]) / "lessons_in.json").exists()


def test_the_window_says_which_turns_dropped_out():
    ctx = ContextBuilder("system", window_n=2, cache=False)
    for turn in (1, 2, 3):
        ctx.add_turn([{"role": "assistant", "content": f"t{turn}"}], turn)
        d = ctx.describe(ctx.build("state"))
    assert d["window_turns"] == [2, 3] and d["dropped_turns"] == [1]
