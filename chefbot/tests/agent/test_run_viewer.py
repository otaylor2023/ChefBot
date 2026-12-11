"""scripts/run_viewer.py and belief_map.py: the synced trace / map / video page, the agent's belief against the truth,
and the batch index (no LLM, no simulator)."""

import json
from pathlib import Path

from chefbot.scripts import belief_map as bm
from chefbot.scripts.run_viewer import build, build_run, partial_credit, run_data
from chefbot.tests.agent.test_run_view import _run

STATE = """TASK STATE

PLAN
  s1  active    Put the pan on a burner

KITCHEN  (what you know: from the map, and from what you have seen and done)
  holding: pan · inside: tomato (seen here 0:16 ago), egg (you put it here 3:17 ago)
  counter_1                     plate, bowl (seen 0:10 ago)
  fridge (not opened yet)
  stove
    burner_3 (turned on by you 0:04 ago)   pot (you put it here 0:43 ago) · inside: onion (you put it here 0:06 ago)
    burner_1, burner_2   (off, nothing on them)
  sink, toaster   (nothing known on them)

PERCEPTION  (latest)
  visible:      plate
"""


def test_the_kitchen_block_is_read_as_where_the_agent_thinks_things_are():
    b = bm.parse_kitchen_block(STATE)
    assert b["held"] == "pan"
    assert b["where"] == {"pan": "held", "tomato": "pan", "egg": "pan", "plate": "counter_1", "bowl": "counter_1",
                          "pot": "burner_3", "onion": "pot"}
    assert b["fixtures"]["fridge"] == "not opened yet" and b["fixtures"]["burner_1"] == "off, nothing on them"
    assert b["notes"]["bowl"] == "seen 0:10 ago" and "sink" in b["fixtures"]


def test_belief_and_truth_differences_are_named():
    fx = {"counter_1": {}, "counter_2": {}, "burner_1": {}, "stove": {}}
    truth = bm.truth_from_world(["held: nothing", "egg: on counter_2", "pan: on burner_1", "plate: on counter_1",
                                 "tomato: inside pan", "burner_1: on", "egg: cook state = raw (0:00 of heat)"])
    assert truth["states"] == {"burner_1": "on"} and truth["where"]["tomato"] == "pan"
    belief = {"held": None, "where": {"egg": "counter_1", "pan": "stove", "tomato": "pan", "bread": "counter_1"}}
    rows = {r["obj"]: r["status"] for r in bm.compare(belief, truth, fx)}
    # egg elsewhere; pan on the stove is the burner; the plate never seen; the bread is not in the kitchen
    assert rows == {"egg": "misplaced", "pan": "ok", "tomato": "ok", "plate": "unknown", "bread": "missing"}


def test_a_logged_belief_keeps_extra_fields_like_confidence():
    entry = {"turn": 3, "map": {"objects": {"egg": {"location": [1, 2], "in": "fridge", "confidence": 0.4, "last_seen": 12.0}}},
             "where": {"egg": {"value": "counter_1", "source": "seen", "t": 30.0}}, "held": {"id": "pan", "label": "pan"},
             "missing": ["salt"]}
    b = bm.belief_from_log(entry)
    assert b["where"] == {"egg": "counter_1", "pan": "held"}
    assert b["meta"]["egg"]["confidence"] == 0.4 and b["meta"]["egg"]["last_seen"] == 12.0
    assert b["meta"]["salt"]["agent_thinks_gone"] and b["notes"]["egg"].startswith("seen")


def _with_states(run: Path) -> Path:
    """The fixture run, with TASK STATEs that know the egg moved only one turn late."""
    for n, where in ((1, "counter"), (2, "counter")):
        q = {"turn": n, "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content":
             f"TASK STATE\n\nKITCHEN  (what you know)\n  holding: nothing\n  {where}    egg\n\nLESSONS\n  - burners first\n"}],
             "tools": [], "response": {"usage": {}, "choices": [{"message": {"content": "x"}}]}}
        (run / "requests" / f"{n:04d}.json").write_text(json.dumps(q))
    return run


def test_each_turn_has_belief_truth_and_their_difference(tmp_path):
    d = run_data(_with_states(_run(tmp_path)))
    by = {t["turn"]: t for t in d["turns"]}
    # after t1 the agent (told at t2) still has the egg on the counter: right; after t2 it never heard of the plate
    assert {r["obj"]: r["status"] for r in by[1]["diff"]} == {"egg": "ok"}
    assert {r["obj"]: (r["status"], r["belief"], r["truth"]) for r in by[2]["diff"]} == {"egg": ("misplaced", "counter", "plate")}
    assert d["layout"]["fixtures"] and by[2]["truth"]["states"] == {"burner_1": "off"}


def test_pages_for_a_run_and_a_batch(tmp_path):
    run = _with_states(_run(tmp_path))
    (run / "video.mp4").write_bytes(b"\0" * 10)
    (run / "video_marks.json").write_text(json.dumps({"fps": 20, "marks": [{"turn": 1, "s": 1.0}, {"turn": 2, "s": 3.5}]}))
    page = build_run(run, tmp_path / "out" / "r")
    html = page.read_text()
    assert (tmp_path / "out" / "r" / "video.mp4").exists() and '"video": "video.mp4"' in html
    assert '"video_s": 3.5' in html and "LESSONS" in html and "\u2014" not in html and "\u2013" not in html
    # a batch: every run gets its page, and the index lists them with partial credit when a scorer logged it
    batch = tmp_path / "batch"
    for i in range(2):
        (batch / f"r{i}").mkdir(parents=True)
        r = _run(batch / f"r{i}")
        end = json.loads((r / "end.json").read_text())
        end["ground_truth"]["partial_credit"] = 0.5 + i / 4
        (r / "end.json").write_text(json.dumps(end))
    index = build([batch], tmp_path / "view").read_text()
    assert '"partial": 0.75' in index and '"page": "run/index.html"' in index and '"page": "r1_run/index.html"' in index
    assert partial_credit(batch / "r0" / "run", json.loads((batch / "r0" / "run" / "end.json").read_text())) == 0.5


def test_a_run_logs_its_belief_each_turn_and_gets_a_viewer_page(tmp_path):
    from chefbot.agent.check.checker import CheckResult
    from chefbot.agent.loop.llm import LLMResponse, ToolCall
    from chefbot.scripts import run_agent

    class Calls:
        def __init__(self, calls):
            self.calls, self.i = calls, 0

        def chat(self, messages, tools=None, **kw):
            name, args = self.calls[min(self.i, len(self.calls) - 1)]
            self.i += 1
            return LLMResponse(None, [ToolCall(f"c{self.i}", name, json.dumps(args))])

    class No:
        def check(self, condition, observation):
            return CheckResult(False, "no")

    calls = [("detect", {"classes": ["egg"]}), ("finish", {"summary": "x", "abandon": True})]
    repo = Path(run_agent.__file__).resolve().parents[2]
    r = run_agent.run(repo / "chefbot/jobs/egg_to_pan.yaml", 0, tmp_path, llm=Calls(calls), judge=No(),
                      operator=lambda x: "abort", quiet=True, env="symbolic", noise="off")
    run = Path(r["run_dir"])
    lines = [json.loads(x) for x in (run / "belief.jsonl").read_text().splitlines()]
    assert [x["turn"] for x in lines][:2] == [0, 1] and lines[0]["map"]["fixtures"] and "where" in lines[0]
    assert not (run / "video.mp4").exists()  # symbolic: no video by default
    d = run_data(run)
    assert d["belief_logged"] and d["turns"][1]["belief"]["source"] == "belief.jsonl"
    assert (run / "viewer" / "index.html").exists()
