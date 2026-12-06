"""Lessons across runs (agent/memory/lessons.py): what a run teaches, counted per (skill, object kind, place kind),
kept in a file, shown to the planner and the executor, and the agent's recall_lessons / note_lesson. No LLM."""

import json
from pathlib import Path

from chefbot.agent.memory.lessons import LessonStore, RunLessons, build, kind_of, phrase, replay
from chefbot.agent.plan.planner import Planner
from chefbot.interface.types import ToolResult
from chefbot.tests.agent.test_memory import REPO, Calls
from chefbot.scripts import run_agent

OK = ToolResult(True, None, "")


def fail(error: str) -> ToolResult:
    return ToolResult(False, error, f"failed: {error}")


def test_kinds_not_instances():
    assert kind_of("counter_2") == "counter" and kind_of("fridge handle_1") == "fridge"
    assert kind_of("wooden_spoon") == "wooden spoon" and kind_of("egg_2") == "egg"
    assert phrase("pick_up", "egg", "fridge") == "pick_up egg from fridge"
    assert phrase("place", "egg", "pan") == "place egg in pan" and phrase("place", "spoon", "counter") == "place spoon on counter"


def test_a_failure_and_the_other_way_that_worked():
    run = RunLessons()
    run.seed_where({"spoon": "counter_1"})
    run.observe("pick_up", {"id": "spoon"}, OK)
    run.observe("place", {"id": "counter_2"}, fail("no_placement"))
    run.observe("place", {"id": "counter_2"}, fail("no_placement"))
    run.observe("place", {"id": "bowl_1"}, OK)
    s = run.stats[("place", "spoon", "counter")]
    assert (s["n"], s["ok"], s["errors"]) == (2, 0, {"no_placement": 2})
    assert s["fixes"] == {"place spoon in bowl": 1}
    assert run.stats[("pick_up", "spoon", "counter")]["ok"] == 1


def test_what_was_done_in_between_and_another_instance():
    run = RunLessons()
    run.observe("close", {"id": "fridge handle_1"}, fail("unreachable"))
    run.observe("detect", {}, OK)
    run.observe("align", {"id": "fridge handle_1"}, OK)
    run.observe("close", {"id": "fridge handle_1"}, OK)
    assert run.stats[("close", "fridge", "")]["fixes"] == {"after align": 1}
    run.observe("align", {"id": "burner_1"}, fail("unreachable"))
    run.observe("align", {"id": "burner_3"}, OK)
    assert run.stats[("align", "burner", "")]["fixes"] == {"a different burner": 1}
    assert run.states == {"fridge_1": "closed"}


def test_naming_mistakes_are_not_lessons():
    run = RunLessons()
    run.observe("pick_up", {"id": "egg_9"}, fail("unknown_id"))
    assert run.stats == {}


def test_a_motion_that_woke_early_counts_with_its_wait():
    run = RunLessons()
    run._held = "egg"
    run.observe("place", {"id": "pan"}, ToolResult(True, None, "still running", {"status": "moving", "object": "egg"}))
    assert run.stats == {}
    run.observe("wait", {}, ToolResult(False, "timeout", "wait: timeout", {"status": "timeout"}))
    assert run.stats[("place", "egg", "pan")]["errors"] == {"timeout": 1}


def test_a_bowl_and_a_pour_is_how_the_egg_got_into_the_pan():
    run = RunLessons()
    run.observe("pick_up", {"id": "egg"}, OK)
    run.observe("place", {"id": "pan"}, fail("timeout"))
    run.observe("place", {"id": "bowl"}, OK)
    run.observe("pick_up", {"id": "bowl"}, OK)
    run.observe("pour", {"id": "pan"}, OK)
    assert run.stats[("place", "egg", "pan")]["fixes"] == {"place egg in bowl, then pour it into the pan": 1}


def test_parked_is_not_a_fix_the_pan_on_the_counter_is():
    run = RunLessons()
    run.seed_where({"egg": "counter_1", "pan": "counter_1"})
    run.observe("pick_up", {"id": "pan"}, OK)
    run.observe("place", {"id": "burner_3"}, OK)
    run.observe("pick_up", {"id": "egg"}, OK)
    run.observe("place", {"id": "pan"}, fail("timeout"))
    run.observe("place", {"id": "bowl"}, OK)  # parked
    assert run.stats[("place", "egg", "pan on burner")]["fixes"] == {"place egg in bowl": 1}
    run.observe("pick_up", {"id": "pan"}, OK)
    run.observe("place", {"id": "counter_1"}, OK)
    run.observe("pick_up", {"id": "egg"}, OK)  # out of the bowl again: that was parking
    run.observe("place", {"id": "pan"}, OK)
    assert run.stats[("place", "egg", "pan on burner")]["fixes"] == {"place egg in pan on counter": 1}


def _store_with_two_runs(tmp_path) -> Path:
    path = tmp_path / "lessons.json"
    for task in ("a", "b"):
        run = RunLessons(task=task, kitchen="robocasa:2")
        run.seed_where({"egg": "fridge"})
        run.observe("pick_up", {"id": "egg"}, fail("unreachable"))
        run.observe("pick_up", {"id": "egg"}, OK)
        run.observe("open", {"id": "drawer_1"}, OK)
        run.notes.append(f"{task}: the egg on the fridge's second shelf is out of reach")
        run.states = {"fridge": "open", "burner_2": "off"}
        run.end("limit_reached", "max_consecutive_errors (pick_up: unreachable x5)", 30)
        LessonStore.commit(path, run)
    return path


def test_the_file_adds_runs_up(tmp_path):
    store = LessonStore.load(_store_with_two_runs(tmp_path))
    s = store.stats[("pick_up", "egg", "fridge")]
    assert (s["n"], s["ok"], s["runs"]) == (4, 2, 2) and s["errors"] == {"unreachable": 2}
    assert len(store.runs) == 2 and store.runs[0]["stuck"] == "pick_up: unreachable x5"
    assert len(store.notes) == 2 and store.kitchens["robocasa:2"]["states"]["fridge"] == "open"


def test_the_digest_is_about_the_plans_things_and_capped(tmp_path):
    store = LessonStore.load(_store_with_two_runs(tmp_path))
    about_egg = store.lines("fry the eggs from the fridge", kitchen="robocasa:2", task="a")
    assert about_egg[0] == "pick_up egg from fridge: failed 2/4 (unreachable x2); worked: retrying (2x)"
    assert any("second shelf" in line for line in about_egg)
    assert any(line.startswith("last run of a") and "stuck on pick_up: unreachable x5" in line for line in about_egg)
    assert any("left: fridge open" in line for line in about_egg)
    assert not any("drawer" in line for line in about_egg)
    assert store.lines("toast the bread") == []
    assert len(store.lines(None, max_lines=2)) == 2
    assert sum(map(len, store.lines(None, max_chars=80))) <= 80


def test_recall_and_note(tmp_path):
    from chefbot.agent.memory.lessons import LessonTools

    store = LessonStore.load(_store_with_two_runs(tmp_path))
    tools = LessonTools(store, RunLessons())
    found = tools.recall_lessons("egg").data["lessons"]
    assert found[0].startswith("pick_up egg from fridge")
    assert tools.recall_lessons("toaster").data["lessons"] == []
    assert tools.note_lesson("pans do not fit in the sink").success and tools.run.notes == ["pans do not fit in the sink"]
    assert not tools.note_lesson("  ").success


def test_lessons_from_a_past_run_log(tmp_path):
    d = tmp_path / "2026-11-27_172600_x_robocasa_s0"
    d.mkdir()
    (d / "start.json").write_text(json.dumps({"task": "x", "env": "robocasa", "layout": 2, "world": ["egg: on counter_1", "pan: on counter_1"]}))
    actions = [("pick_up", {"id": "egg"}, True, None), ("place", {"id": "pan"}, False, "timeout"),
               ("align", {"id": "burner_3"}, True, None), ("place", {"id": "pan"}, True, None)]  # fmt: skip
    lines = [{"kind": "action", "turn": i + 1, "tool": t, "args": a, "result": {"success": ok, "error": e, "message": ""}, "data": {}}
             for i, (t, a, ok, e) in enumerate(actions)]  # fmt: skip
    lines.append({"kind": "run_end", "turn": 4, "outcome": "finished", "summary": "done"})
    (d / "run.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    run = replay(d)
    assert run.kitchen == "robocasa:2" and run.outcome == "finished"
    assert run.stats[("pick_up", "egg", "counter")]["ok"] == 1
    assert run.stats[("place", "egg", "pan on counter")]["fixes"] == {"after align": 1}  # the pan's own place, too
    store, used = build([d, d], env="robocasa")  # the same run twice (a copy) counts once
    assert used == 1 and store.runs[0]["date"] == "2026-11-27"
    assert build([d], env="symbolic")[1] == 0


def test_the_planner_is_told_the_lessons():
    class Fake:
        def __init__(self):
            self.messages = None

        def chat(self, messages, tools=None, **kw):
            from chefbot.agent.loop.llm import LLMResponse, ToolCall

            self.messages = messages
            return LLMResponse(None, [ToolCall("c1", "cannot_do", json.dumps({"reason": "test"}))])

    llm = Fake()
    Planner(llm, "plan it").plan("fry an egg", "fridge", "- pick_up(id)", lessons="place egg in pan: failed 3/3 (timeout x3)")
    assert "LESSONS FROM PAST RUNS" in llm.messages[1]["content"] and "failed 3/3" in llm.messages[1]["content"]
    Planner(llm, "plan it").plan("fry an egg", "fridge", "- pick_up(id)")
    assert "LESSONS" not in llm.messages[1]["content"]


# -- through run_agent (the symbolic kitchen, a scripted LLM) ----------------------------------------------------

EGG_VIA_PAN_THEN_BOWL = [
    ("go_to", {"place": "counter_1"}), ("detect", {}), ("align", {"id": "egg"}), ("pick_up", {"id": "egg"}),
    ("go_to", {"place": "counter_2"}), ("detect", {}), ("align", {"id": "pan"}), ("place", {"id": "pan"}),
    ("place", {"id": "pan"}), ("go_to", {"place": "counter_1"}), ("detect", {}), ("align", {"id": "bowl"}),
    ("place", {"id": "bowl"}), ("pick_up", {"id": "bowl"}), ("go_to", {"place": "counter_2"}), ("detect", {}),
    ("align", {"id": "pan"}), ("pour", {"id": "pan"}), ("note_lesson", {"text": "an egg goes into a pan by a bowl"}),
    ("complete", {"step_id": "s1"}), ("finish", {"summary": "done"}),
]  # fmt: skip


def _run(tmp_path, job, calls, **kw):
    llm = Calls(calls)
    r = run_agent.run(REPO / f"chefbot/jobs/{job}.yaml", 0, tmp_path, llm=llm, operator=lambda x: "abort", quiet=True,
                      env="symbolic", noise="off", **kw)  # fmt: skip
    return llm, r


def test_the_affordance_always_fails_and_the_bowl_works(tmp_path):
    _, r = _run(tmp_path, "lessons_egg_1", EGG_VIA_PAN_THEN_BOWL)
    assert r["success"] is True
    errors = [json.loads(x)["result"]["error"] for x in (Path(r["run_dir"]) / "run.jsonl").read_text().splitlines()
              if json.loads(x).get("tool") == "place"]  # fmt: skip
    assert errors[:2] == ["timeout", "timeout"]


def test_a_run_writes_its_lessons_and_the_next_one_sees_them(tmp_path):
    path = tmp_path / "lessons.json"
    llm1, r1 = _run(tmp_path / "a", "lessons_egg_1", EGG_VIA_PAN_THEN_BOWL, lessons=path)
    assert "LESSONS FROM PAST RUNS" not in llm1.sent[0]  # an empty file: nothing to show
    start = json.loads((Path(r1["run_dir"]) / "start.json").read_text())
    assert {"recall_lessons", "note_lesson"} <= set(start["tools"]) and start["lessons"]["keys"] == 0
    store = LessonStore.load(path)
    assert store.stats[("place", "egg", "pan on counter")]["fixes"] == {"place egg in bowl, then pour it into the pan on counter": 1}
    assert store.notes[0]["text"] == "an egg goes into a pan by a bowl" and store.runs[0]["outcome"] == "finished"

    llm2, _ = _run(tmp_path / "b", "lessons_egg_3", [("recall_lessons", {"query": "egg pan"}), ("finish", {"summary": "x", "abandon": True})],
                   lessons=path)  # fmt: skip
    section = llm2.sent[0].split("LESSONS FROM PAST RUNS", 1)[1].split("\n\n", 1)[0]
    assert "place egg in pan on counter: failed 2/2 (timeout x2); worked: place egg in bowl, then pour it into the pan on counter" in section
    assert len(LessonStore.load(path).runs) == 2


def test_without_a_lessons_file_nothing_changes(tmp_path):
    llm, r = _run(tmp_path, "lessons_egg_1", [("finish", {"summary": "x", "abandon": True})])
    assert "LESSONS" not in llm.sent[0]
    start = json.loads((Path(r["run_dir"]) / "start.json").read_text())
    assert "recall_lessons" not in start["tools"] and start["lessons"] is None


def test_the_scripted_curve_lessons_turn_failures_into_successes(tmp_path):
    from chefbot.scripts.lessons_curve import run_curve

    without = run_curve(tmp_path / "none", retries=4, lessons=False)
    with_lessons = run_curve(tmp_path / "lessons", retries=4, lessons=True)
    assert [r["success"] for r in without] == [False, False, False]
    assert [r["success"] for r in with_lessons] == [False, True, True]
    assert all(r["failed_calls"] == 0 for r in with_lessons[1:])


# -- the reflection turn (memory/reflect.py): at the end, the agent writes its own lessons with note_lesson ----------


class Reflecting(Calls):
    """The scripted run, then a reflection reply with the given note_lesson texts (or an API error)."""

    def __init__(self, calls, notes=(), fail=False):
        super().__init__(calls)
        self.notes, self.fail, self.reflection = list(notes), fail, None

    def chat(self, messages, tools=None, **kw):
        from chefbot.agent.loop.llm import LLMError, LLMResponse, ToolCall

        if isinstance(messages[0]["content"], str) and messages[0]["content"].startswith("The run is over."):
            self.reflection = {"messages": messages, "tools": [t["function"]["name"] for t in tools or []]}
            if self.fail:
                raise LLMError("HTTP 403: key limit")
            calls = [ToolCall(f"n{i}", "note_lesson", json.dumps({"text": t})) for i, t in enumerate(self.notes)]
            return LLMResponse(None, calls, prompt_tokens=900, completion_tokens=60, cost_usd=0.01)
        return super().chat(messages, tools, **kw)


def _reflect_run(tmp_path, llm, job="lessons_egg_1", **kw):
    return run_agent.run(REPO / f"chefbot/jobs/{job}.yaml", 0, tmp_path, llm=llm, operator=lambda x: "abort", quiet=True,
                         env="symbolic", noise="off", **kw)  # fmt: skip


def test_the_reflection_turn_writes_the_agents_lessons_and_the_next_run_sees_them(tmp_path):
    path = tmp_path / "lessons.json"
    note = "an egg does not go into a pan directly; put it in a bowl and pour it into the pan"
    llm = Reflecting(EGG_VIA_PAN_THEN_BOWL[:-3] + EGG_VIA_PAN_THEN_BOWL[-2:], notes=[note, "  "])
    r = _reflect_run(tmp_path / "a", llm, lessons=path)
    assert llm.reflection["tools"] == ["note_lesson"]  # offered only note_lesson
    shown = llm.reflection["messages"][1]["content"]
    assert "place egg in pan on counter: failed 2/2" in shown and "HOW THE RUN ENDED: finished" in shown
    assert "place(id=\"pan\") ERR timeout" in shown and "NOTES ALREADY WRITTEN BY PAST RUNS: none" in shown
    assert [n["text"] for n in LessonStore.load(path).notes] == [note]  # the empty one refused
    end = json.loads((Path(r["run_dir"]) / "end.json").read_text())
    assert end["reflection"]["notes"] == [note] and len(end["reflection"]["refused"]) == 1
    assert end["totals"]["cost_usd"] >= 0.01  # its cost counts
    records = [json.loads(x) for x in (Path(r["run_dir"]) / "run.jsonl").read_text().splitlines()]
    assert records[-1]["kind"] == "reflection" and (Path(r["run_dir"]) / "reflection.json").exists()

    llm2 = Reflecting([("finish", {"summary": "x", "abandon": True})])
    _reflect_run(tmp_path / "b", llm2, job="lessons_egg_3", lessons=path)
    assert note in llm2.sent[0]  # the next run is shown the agent's own lesson
    assert note in llm2.reflection["messages"][1]["content"]  # and is told it is already written


def test_a_failed_reflection_keeps_the_counts(tmp_path):
    path = tmp_path / "lessons.json"
    r = _reflect_run(tmp_path, Reflecting(EGG_VIA_PAN_THEN_BOWL, fail=True), lessons=path)
    store = LessonStore.load(path)
    assert store.stats[("place", "egg", "pan on counter")]["n"] == 2 and len(store.runs) == 1
    end = json.loads((Path(r["run_dir"]) / "end.json").read_text())
    assert "key limit" in end["reflection"]["error"] and end["reflection"]["notes"] == []


def test_no_reflect_and_no_lessons_file_mean_no_reflection_call(tmp_path):
    llm = Reflecting([("finish", {"summary": "x", "abandon": True})], notes=["x"])
    _reflect_run(tmp_path / "a", llm, lessons=tmp_path / "l.json", reflect=False)
    _reflect_run(tmp_path / "b", llm)
    assert llm.reflection is None
