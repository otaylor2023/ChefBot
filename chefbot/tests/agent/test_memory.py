"""The executor's memory beyond the window: what acting on things taught (LEARNED BY DOING, after MessyMem's
interaction analyzer), and the kitchen memory kept across runs (run_agent --memory)."""

import json
from pathlib import Path

import pytest
import yaml

from chefbot.agent.loop.llm import LLMResponse, ToolCall
from chefbot.agent.world.map import WorldMap
from chefbot.scripts import run_agent

REPO = Path(run_agent.__file__).resolve().parents[2]


class Calls:
    def __init__(self, calls):
        self.calls, self.i, self.sent = calls, 0, []

    def chat(self, messages, tools=None, **kw):
        last = messages[-1]["content"]
        self.sent.append(last if isinstance(last, str) else "".join(x.get("text", "") for x in last))
        name, args = self.calls[min(self.i, len(self.calls) - 1)]
        self.i += 1
        return LLMResponse(None, [ToolCall(f"c{self.i}", name, json.dumps(args))])


def _run(tmp_path, job, calls, **kw):
    llm = Calls(calls)
    r = run_agent.run(REPO / f"chefbot/jobs/{job}.yaml", 0, tmp_path, llm=llm, operator=lambda x: "abort", quiet=True,
                      env="symbolic", noise="off", **kw)  # fmt: skip
    return llm, r


def test_a_failure_and_what_fixed_it_are_learned_for_the_whole_run(tmp_path):
    calls = [("pick_up", {"id": "egg"}), ("go_to", {"place": "fridge"}), ("detect", {}), ("open", {"id": "fridge handle_1"}),
             ("detect", {"classes": ["egg"]}), ("align", {"id": "egg"}), ("pick_up", {"id": "egg"}),
             ("finish", {"summary": "x", "abandon": True})]  # fmt: skip
    llm, _ = _run(tmp_path, "egg_to_pan", calls)
    assert "LEARNED BY DOING" not in llm.sent[0]
    after_fail = llm.sent[1]
    assert "pick_up egg: unknown_id 1x; not solved yet" in after_fail or "pick_up egg: not_visible 1x; not solved yet" in after_fail
    final = llm.sent[-1]
    learned = next(line for line in final.splitlines() if line.strip().startswith("pick_up egg:"))
    assert "then it worked after go_to, detect, open, align" in learned


def test_the_kitchen_memory_is_saved_and_the_next_run_starts_from_it(tmp_path):
    memory = tmp_path / "kitchen.yaml"
    _, r1 = _run(tmp_path / "a", "seq_mug_B", [("finish", {"summary": "x", "abandon": True})], memory=memory)
    assert memory.exists() and json.loads((Path(r1["run_dir"]) / "start.json").read_text())["memory"]["loaded"] is False
    saved = yaml.safe_load(memory.read_text())
    assert saved["objects"]["mug"]["in"] == "counter_1"  # what this run knew: the env's map
    saved["objects"]["mug"]["in"] = "cabinet_2"  # as if the last run had put it away there
    memory.write_text(yaml.safe_dump(saved))
    llm, r2 = _run(tmp_path / "b", "seq_mug_B", [("finish", {"summary": "x", "abandon": True})], memory=memory)
    assert json.loads((Path(r2["run_dir"]) / "start.json").read_text())["memory"]["loaded"] is True
    kitchen = llm.sent[0].split("KITCHEN", 1)[1]
    cab = next(line for line in kitchen.splitlines() if line.strip().startswith("cabinet_2"))
    assert "mug" in cab


def test_without_memory_the_run_starts_from_the_envs_map(tmp_path):
    llm, _ = _run(tmp_path, "seq_mug_B", [("finish", {"summary": "x", "abandon": True})])
    kitchen = llm.sent[0].split("KITCHEN", 1)[1]
    assert "mug" in next(line for line in kitchen.splitlines() if line.strip().startswith("counter_1"))


# -- the kitchen memory between sessions (agent/world/map.py: the saved: header, fading, the kitchen it is of) -------


def _saved_mug(conf=0.95, enclosed=False, kitchen="symbolic:default", at="2026-12-05T10:00:00+00:00"):
    spec = {"location": [1.0, 0.0], "in": "cabinet_2", "source": "seen", "conf": conf, **({"enclosed": True} if enclosed else {})}
    return {"saved": {"at": at, "kitchen": kitchen, "run_s": 100.0},
            "fixtures": {"cabinet_2": {"location": [1.0, 0.0]}}, "objects": {"mug": spec}}  # fmt: skip


def test_a_saved_belief_fades_for_the_time_between_sessions():
    from chefbot.agent.world.belief import PRIOR, band

    now = WorldMap.from_dict(_saved_mug(), age_s=0).get("mug")
    assert now.conf == pytest.approx(0.95 * PRIOR) and band(now.conf) == "sure"
    hour = WorldMap.from_dict(_saved_mug(), age_s=3600).get("mug")  # open: half-life 30 min
    assert hour.conf == pytest.approx(0.95 * PRIOR * 0.3) and "saved 60 min ago" in hour.note  # down to belief.FLOOR
    closed = WorldMap.from_dict(_saved_mug(enclosed=True), age_s=3600).get("mug")  # in a closed cabinet: 60 min
    assert closed.conf == pytest.approx(0.95 * PRIOR * 0.5) and band(closed.conf) == "probably"
    days = WorldMap.from_dict(_saved_mug(), age_s=3 * 86400).get("mug")
    assert "saved 3 days ago" in days.note and days.conf > 0  # faded, never dropped: only misses lose it


def test_the_wall_clock_since_saved_is_the_default_age():
    old = WorldMap.from_dict(_saved_mug(at="2020-01-01T00:00:00+00:00")).get("mug")
    assert "days ago" in old.note


def test_another_kitchens_memory_is_refused_and_a_map_without_the_header_loads_as_before():
    from chefbot.agent.world.map import MemoryMismatch

    with pytest.raises(MemoryMismatch):
        WorldMap.from_dict(_saved_mug(kitchen="robocasa:2"), kitchen="robocasa:5")
    plain = _saved_mug()
    del plain["saved"]
    assert WorldMap.from_dict(plain, kitchen="robocasa:5", age_s=86400).get("mug").conf == pytest.approx(0.95 * 0.85)


def test_a_run_saves_the_header_and_a_second_session_after_hours_starts_less_sure(tmp_path):
    memory = tmp_path / "kitchen.yaml"
    _run(tmp_path / "a", "seq_mug_B", [("finish", {"summary": "x", "abandon": True})], memory=memory)
    saved = yaml.safe_load(memory.read_text())
    assert saved["saved"]["kitchen"] == "symbolic:default" and "at" in saved["saved"]
    _, r2 = _run(tmp_path / "b", "seq_mug_B", [("finish", {"summary": "x", "abandon": True})], memory=memory, memory_age_h=24)
    start = json.loads((Path(r2["run_dir"]) / "start.json").read_text())["memory"]
    assert start["loaded"] is True and start["age_h"] == 24 and start["kitchen"] == "symbolic:default"


def test_a_memory_of_another_kitchen_is_not_loaded_nor_overwritten(tmp_path):
    memory = tmp_path / "kitchen.yaml"
    memory.write_text(yaml.safe_dump(_saved_mug(kitchen="robocasa:2")))
    before = memory.read_text()
    _, r = _run(tmp_path / "a", "seq_mug_B", [("finish", {"summary": "x", "abandon": True})], memory=memory)
    start = json.loads((Path(r["run_dir"]) / "start.json").read_text())["memory"]
    assert start["loaded"] is False and "robocasa:2" in start["not_loaded"] and memory.read_text() == before
