"""run_viewer / belief_map: objects the agent gave up as missing, confidence bands, appliances and lids, the index's
columns that tell runs of one task apart, and a run with no belief log (no LLM, no simulator)."""

import json
from pathlib import Path

from chefbot.scripts import belief_map as bm
from chefbot.scripts.run_viewer import build, build_run, run_data, summary_row
from chefbot.scripts.to_harbor import map_text
from chefbot.tests.agent.test_run_view import _run

FX = {"fridge": {}, "counter_1": {}, "stove": {}, "burner_1": {}, "burner_3": {}}


def test_an_object_given_up_but_there_is_believed_gone_and_counts_as_a_difference():
    # belief.jsonl as run_agent logs it: the map entry stays (in the fridge, band lost) and the name is in "missing"
    entry = {"turn": 3, "map": {"objects": {"tomato": {"in": "fridge", "confidence": 0.0, "band": "lost", "misses": 2},
                                            "egg": {"in": "counter_1", "confidence": 0.5}}},
             "where": {"tomato": {"value": "fridge", "source": "map", "t": 0.0}}, "held": None, "missing": ["tomato"]}
    b = bm.belief_from_log(entry)
    truth = bm.truth_from_world(["held: nothing", "tomato: inside fridge", "egg: on counter_1"])
    rows = {r["obj"]: r for r in bm.compare(b, truth, FX)}
    assert rows["tomato"]["status"] == "gone" and rows["tomato"]["gave_up"] and rows["tomato"]["band"] == "lost"
    assert rows["egg"]["status"] == "ok" and rows["egg"]["band"] == "probably"  # band from the confidence
    # given up and truly gone: the agent is right; given up and truly elsewhere: it does not know where
    assert {r["obj"]: r["status"] for r in bm.compare(b, bm.truth_from_world(["egg: on counter_1"]), FX)}["tomato"] == "ok"
    moved = bm.truth_from_world(["tomato: on counter_1", "egg: on counter_1"])
    assert {r["obj"]: r["status"] for r in bm.compare(b, moved, FX)}["tomato"] == "unknown"
    # band "lost" alone (no missing list) is given up too
    b2 = bm.belief_from_log({"turn": 1, "map": {"objects": {"tomato": {"in": "fridge", "confidence": 0.05}}}})
    assert {r["obj"]: r["status"] for r in bm.compare(b2, truth, FX)}["tomato"] == "gone"
    text = map_text({"turn": 3, "belief": {"source": "belief.jsonl"}, "diff": list(rows.values())})
    assert "tomato: believed gone (gave it up as missing (map said fridge, lost)" in text


def test_the_task_state_missing_line_bands_and_lids_are_read():
    state = """TASK STATE

KITCHEN  (what you know)
  holding: nothing
  fridge (seen closed 0:00 ago)
  counter_1                     plate (probably; seen here 40:00 ago), bowl (maybe; looked here 1x, not seen)
  stove
    burner_3 (turned on by you 0:00 ago)   saucepan (you put it here 0:28 ago) · on: saucepan lid (you put it here 0:02 ago), egg (seen here 0:05 ago)
  +4 other objects the steps do not name (pan, cup); detect or nearby shows what is around you
  missing: tomato (map said fridge; not found there)
"""
    b = bm.parse_kitchen_block(state)
    assert b["where"]["saucepan lid"] == "saucepan" and b["where"]["egg"] == "saucepan"
    assert b["where"]["tomato"] == "fridge" and b["meta"]["tomato"]["agent_thinks_gone"]
    assert b["meta"]["plate"]["band"] == "probably" and b["meta"]["bowl"]["band"] == "maybe"
    assert not any(k.startswith("+") or k.startswith("missing") for k in b["fixtures"])
    truth = bm.truth_from_world(["tomato: inside fridge", "saucepan_lid: on saucepan", "saucepan: on burner_3",
                                 "egg: inside saucepan", "plate: on counter_1", "bowl: on counter_1"])
    rows = {r["obj"]: r["status"] for r in bm.compare(b, truth, FX)}
    # "saucepan lid" (the map's label) and "saucepan_lid" (the kitchen state's name) are one object
    assert rows == {"tomato": "gone", "saucepan_lid": "ok", "egg": "ok", "saucepan": "ok", "plate": "ok", "bowl": "ok"}


def test_a_lid_believed_on_the_pot_but_set_down_beside_it_is_misplaced():
    belief = {"held": None, "where": {"saucepan": "burner_1", "saucepan_lid": "saucepan"}}
    truth = bm.truth_from_world(["saucepan: on burner_1", "saucepan_lid: on stove", "saucepan: uncovered"])
    assert {r["obj"]: r["status"] for r in bm.compare(belief, truth, FX)}["saucepan_lid"] == "misplaced"


def test_the_truth_keeps_appliance_power_doors_lids_and_cook_states():
    t = bm.truth_from_world(["microwave: on (for 0:12)", "microwave: closed", "toaster: off", "fridge: open",
                             "burner_3: on (for 0:00)", "saucepan: covered by saucepan_lid", "pot: uncovered",
                             "egg: cook state = set (3:03 of heat)", "saucepan_lid: on saucepan"])
    assert t["power"] == {"microwave": "on", "toaster": "off", "burner_3": "on"}
    assert t["doors"] == {"microwave": "closed", "fridge": "open"}
    assert t["lids"] == {"saucepan": "saucepan_lid", "pot": None} and t["cook"] == {"egg": "set"}
    assert t["where"] == {"saucepan_lid": "saucepan"}


def test_a_run_with_no_belief_says_so_and_shows_the_truth_only(tmp_path):
    run = _run(tmp_path)  # no belief.jsonl, and its TASK STATE has no KITCHEN block
    (run / "start.json").write_text(json.dumps({"task": "t", "env": "nowhere", "seed": 0,
                                                "world": ["held: nothing", "egg: on counter", "burner_1: off"]}))
    d = run_data(run)
    assert not d["belief_logged"] and d["belief_none"] and "no belief recorded" in d["belief_note"]
    assert all(r["status"] == "nobelief" for t in d["turns"] for r in t["diff"])
    html = build_run(run, tmp_path / "page").read_text()
    assert "no belief recorded" in html and "—" not in html and "–" not in html


def _start(run: Path, **extra) -> None:
    start = json.loads((run / "start.json").read_text())
    start.update(extra)
    (run / "start.json").write_text(json.dumps(start))


def test_the_index_tells_runs_of_one_task_apart(tmp_path):
    batch = tmp_path / "runs_retries4"
    for folder, lessons in (("episode2_lessons", {"path": "l.json", "keys": 8, "runs": 1}), ("episode2_none", None)):
        (batch / folder).mkdir(parents=True)
        run = _run(batch / folder)
        _start(run, task="fried_sausage__near", layout=5, style=5, library="jack", lessons=lessons,
               config={"kitchen_view": "relevant"}, git_commit="abc123", memory={"path": None, "loaded": False})
    rows = {r["folder"]: r for r in (summary_row(r, batch) for r in sorted(batch.glob("*/run")))}
    assert set(rows) == {"episode2_lessons", "episode2_none"}
    a, b = rows["episode2_lessons"], rows["episode2_none"]
    assert a["lessons"] == "on (8 keys, 1 runs)" and b["lessons"] == "off"
    assert a["variant"] == "near" and a["layout"] == 5 and a["style"] == 5 and a["library"] == "jack"
    assert a["kitchen_view"] == "relevant" and a["commit"] == "abc123" and a["memory"] == "off"
    index = build([batch], tmp_path / "view").read_text()
    assert '"folder": "episode2_lessons"' in index and '"folder": "episode2_none"' in index and "kitchen view" in index
