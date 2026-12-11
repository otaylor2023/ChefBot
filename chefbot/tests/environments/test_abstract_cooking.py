"""Abstract foods and liquids with simulated cook stages, drain, and a dish served in its pan (abstract_ops.py): the
Shrimp Pasta al Pomodoro case. Two burners heat at once; the checks read the final state, not the calls made.
Cook stages are SIMULATED seconds of heat, not food-safety measurements."""
import re

import pytest

from chefbot.environments.abstract_ops import AbstractError, AbstractKitchen, View
from chefbot.environments.success import check_success

LABELS = {"saucepan": "saucepan", "pan": "pan", "burner_1": "burner", "burner_2": "burner", "counter_1": "counter"}
COOK = {"water": {"warm": 30, "boiling": 300},
        "pasta": {"cooking": 15, "cooked": 540, "overcooked": 780, "in": "boiling water"},
        "garlic": {"fragrant": 45}, "crushed tomatoes": {"simmering": 30, "simmered": 420},
        "shrimp": {"cooking": 10, "cooked": 180, "overcooked": 300}}
REQ = {"add": [{"item": "pasta", "amount": 250, "unit": "g", "cooked": True},
               {"item": "shrimp", "amount": 250, "unit": "g", "cooked": True},
               {"item": "parmesan", "amount": 30, "unit": "g", "cooked": False}],
       "stage": [{"item": "pasta", "stage": "cooked", "drained": True}, {"item": "shrimp", "stage": "cooked"},
                 {"item": "crushed tomatoes", "stage": "simmered"}, {"item": "garlic", "stage": "fragrant"}],
       "combine": {"stir_s": 30}}


def kitchen():
    return AbstractKitchen({
        "pantry": {"pasta": {"amount": 250, "unit": "g", "form": "dry"}, "shrimp": {"amount": 250, "unit": "g"},
                   "garlic": {"amount": 3, "unit": "count", "form": "minced"},
                   "crushed tomatoes": {"amount": 400, "unit": "g"}, "parmesan": {"amount": 30, "unit": "g"}},
        "cook": COOK, "start": {"saucepan": {"water": {"amount": 3000, "unit": "ml", "form": "pre-salted"}}},
        "serve_in": "pan", "require": REQ})


class Clock:
    """Steps simulated time; heating names the containers on a lit burner."""

    def __init__(self, k):
        self.k, self.t = k, 0.0
        self.k.update(self.view(()))

    def view(self, heating, stirring=None, t=None):
        w = {"saucepan": ("on", "burner_1"), "pan": ("on", "burner_2")}
        return View({}, w, {}, set(heating), stirring, set(), LABELS, self.t if t is None else t)

    def run(self, seconds, heating=("saucepan", "pan"), stirring=None, step=5.0):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t = min(end, self.t + step)
            self.k.update(self.view(heating, stirring))

    def facts(self):
        return self.k.facts(self.view(()))


def correct(c: Clock, shrimp_s=200, drain=True, stir=40):
    k, v = c.k, lambda: c.view(())
    c.run(310, heating=("saucepan",))                        # water on: boils at 5:00
    assert k.stage("water") == "boiling"
    k.add("pasta", 250, "g", "saucepan", v())
    k.add("garlic", 3, "clove", "pan", v())
    c.run(60)                                                # both burners: garlic fragrant
    k.add("crushed tomatoes", 400, "g", "pan", v())
    c.run(430)                                               # sauce simmered (7:10)
    k.add("shrimp", 250, "g", "pan", v())
    c.run(shrimp_s)                                          # pasta now 8:10 + ... in boiling water
    if drain:
        k.drain("saucepan", "pan", v())
    c.run(stir, heating=("pan",), stirring="pan")
    c.run(1, heating=())                                     # both burners off
    k.add("parmesan", 30, "g", "pan", v())
    return c.facts()


def met(facts):
    return [l for l in facts if l.startswith("dish needs")]


def test_water_must_boil_before_pasta_cooks():
    c = Clock(kitchen())
    c.k.add("pasta", 250, "g", "saucepan", c.view(()))
    c.run(200, heating=("saucepan",))                        # water still heating: no pasta heat
    assert c.k.stage("water") == "warm" and c.k.heat.get("pasta", 0) == 0
    c.run(200, heating=("saucepan",))
    assert c.k.stage("water") == "boiling" and c.k.heat["pasta"] > 0
    assert any("the water in the saucepan is boiling" in e for e in c.k.events)


def test_the_correct_sequence_meets_every_requirement():
    facts = correct(Clock(kitchen()))
    lines = met(facts)
    assert lines and all(": met" in l for l in lines), lines
    assert any(re.match(r"pan: contains pasta \(250 g, dry, cooked after 9:\d\d of heat, drained, abstract\)", l)
               for l in facts) or any("pan: contains pasta" in l and "drained" in l for l in facts)


@pytest.mark.parametrize("case,kwargs,broken", [
    ("uncooked shrimp combined", {"shrimp_s": 60}, "dish needs shrimp cooked: cooking"),
    ("overcooked shrimp", {"shrimp_s": 320}, "dish needs shrimp cooked: overcooked"),
    ("no drain", {"drain": False}, "dish needs pasta cooked, drained: missing"),
    ("not stirred after the drain", {"stir": 10}, "dish needs everything combined in the pan (stirred 30 s after the drain): short"),
])
def test_negative_sequences_fail_the_final_state(case, kwargs, broken):
    lines = met(correct(Clock(kitchen()), **kwargs))
    assert any(l.startswith(broken) for l in lines), (case, lines)


def test_a_burner_left_on_fails_the_job_rule():
    facts = correct(Clock(kitchen())) + ["burner_2: on"]
    ok, _ = _check(facts)
    assert not ok
    assert _check(correct(Clock(kitchen())) + ["burner_1: off", "burner_2: off"])[0]


def _check(facts):
    """The job's rule shape: every dish requirement met, no burner on, nothing spoiled."""
    rules = {"require": [re.escape(l.split(": met")[0]) + ": met" for l in met(facts) if ": met" in l]
             + [r"dish needs shrimp cooked: met"],
             "forbid": [r"burner_\w+: on", "overcooked", "burnt"]}
    res = check_success(rules, facts)
    return res["success"], res


@pytest.mark.parametrize("call,code", [
    (lambda k, v: k.drain("pan", "saucepan", v), "nothing_to_drain"),      # the pan holds no water
    (lambda k, v: k.drain("saucepan", "pan", v), "nothing_to_drain"),      # only water so far
])
def test_drain_refusals(call, code):
    c = Clock(kitchen())
    with pytest.raises(AbstractError) as e:
        call(c.k, c.view(()))
    assert e.value.code == code


def test_drain_without_a_destination_holds_the_pasta_out_of_the_water():
    """The pasta done before the sauce: lifted out and held over the pot, it stops cooking; later tipped into the pan."""
    c = Clock(kitchen())
    c.run(310, heating=("saucepan",))
    c.k.add("pasta", 250, "g", "saucepan", c.view(()))
    c.run(560, heating=("saucepan",))
    assert c.k.stage("pasta") == "cooked"
    assert "lifted out" in c.k.drain("saucepan", None, c.view(()))
    c.run(400, heating=("saucepan",))                        # would be overcooked in the water by now
    assert c.k.stage("pasta") == "cooked" and any("lifted out of the water" in l for l in c.facts())
    with pytest.raises(AbstractError):
        c.k.drain("saucepan", "saucepan", c.view(()))         # already held
    c.k.drain("saucepan", "pan", c.view(()))
    assert "pasta" in c.k.contents["pan"] and "pasta" not in c.k.contents["saucepan"]


def test_look_into_reports_each_abstract_stage_and_its_heat():
    """What check_doneness shows the agent: the water's and the pasta's simulated stages, not 'no food'."""
    c = Clock(kitchen())
    c.run(310, heating=("saucepan",))
    c.k.add("pasta", 250, "g", "saucepan", c.view(()))
    c.run(100, heating=("saucepan",))
    rows = {r["label"]: r for r in c.k.look_into("saucepan")}
    assert rows["water"]["stage"] == "boiling" and rows["water"]["amount"] == ""
    assert rows["pasta"]["stage"] == "cooking" and rows["pasta"]["amount"] == "250 g"
    assert rows["pasta"]["at"]["cooked"] == "9:00" and rows["pasta"]["stages"][0] == "raw"
    c.k.drain("saucepan", None, c.view(()))
    assert "lifted out of the water" in {r["label"]: r for r in c.k.look_into("saucepan")}["pasta"]["notes"]
    assert c.k.look_into("pan") == []


def test_a_stir_with_an_occasional_still_sample_counts_in_full_and_stopping_adds_at_most_one_interval():
    """Third UI agent run: stir(30) twice (31 s each) counted 54 s, as one 0.5 s sample in ten read the spoon still."""
    c = Clock(kitchen())
    c.run(310, heating=("saucepan",))
    c.k.add("pasta", 250, "g", "saucepan", c.view(()))
    c.run(560, heating=("saucepan",))
    c.k.drain("saucepan", "pan", c.view(()))
    for i in range(120):                                     # 60 s at 0.5 s updates, every 10th sample still
        c.t += 0.5
        c.k.update(c.view(("pan",), stirring=None if i % 10 == 9 else "pan"))
    assert 59.5 <= c.k.stirred_after_drain["pan"] <= 60.0
    c.run(20, heating=("pan",), stirring=None, step=0.5)     # the spoon out: at most one more interval
    assert c.k.stirred_after_drain["pan"] <= 60.5
